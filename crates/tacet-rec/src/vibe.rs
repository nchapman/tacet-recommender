use crate::error::{RecError, Result};
use crate::math::l2_normalize_inplace;
use moka::sync::Cache;
use ort::session::{Session, builder::AutoDevicePolicy};
use ort::value::Tensor;
use parking_lot::Mutex;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use tokenizers::{Tokenizer, TruncationParams};

struct VibeWorker {
    encoder: Session,
    head: Session,
}

#[cfg(target_os = "macos")]
fn trim_os_allocator() {
    unsafe extern "C" {
        fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
    }
    unsafe {
        malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn trim_os_allocator() {
    unsafe extern "C" {
        fn malloc_trim(pad: usize) -> i32;
    }
    unsafe {
        malloc_trim(0);
    }
}

#[cfg(not(any(target_os = "macos", all(target_os = "linux", target_env = "gnu"))))]
fn trim_os_allocator() {}

fn build_worker(enc_path: &Path, head_path: &Path, low_memory: bool) -> Result<VibeWorker> {
    let env = crate::shared_ort_env()?;
    let mut enc_b = Session::builder(env)
        .map_err(|e| RecError::Onnx(format!("session builder: {e}")))?
        .with_auto_device(AutoDevicePolicy::PreferCPU)
        .map_err(|e| RecError::Onnx(format!("auto_device: {e}")))?
        .with_intra_threads(1)
        .map_err(|e| RecError::Onnx(format!("intra_threads: {e}")))?
        .with_inter_threads(1)
        .map_err(|e| RecError::Onnx(format!("inter_threads: {e}")))?;
    if low_memory {
        enc_b = enc_b
            .with_memory_pattern(false)
            .map_err(|e| RecError::Onnx(format!("memory_pattern: {e}")))?;
    }
    let encoder = enc_b
        .commit_from_file(enc_path)
        .map_err(|e| RecError::Onnx(format!("failed to load {}: {e}", enc_path.display())))?;

    let mut head_b = Session::builder(env)
        .map_err(|e| RecError::Onnx(format!("session builder: {e}")))?
        .with_auto_device(AutoDevicePolicy::PreferCPU)
        .map_err(|e| RecError::Onnx(format!("auto_device: {e}")))?
        .with_intra_threads(1)
        .map_err(|e| RecError::Onnx(format!("intra_threads: {e}")))?
        .with_inter_threads(1)
        .map_err(|e| RecError::Onnx(format!("inter_threads: {e}")))?;
    if low_memory {
        head_b = head_b
            .with_memory_pattern(false)
            .map_err(|e| RecError::Onnx(format!("memory_pattern: {e}")))?;
    }
    let head = head_b
        .commit_from_file(head_path)
        .map_err(|e| RecError::Onnx(format!("failed to load {}: {e}", head_path.display())))?;

    Ok(VibeWorker { encoder, head })
}

pub struct OnnxVibeEncoder {
    tok_path: PathBuf,
    enc_path: PathBuf,
    head_path: PathBuf,
    low_memory: bool,
    tokenizer: Mutex<Option<Tokenizer>>,
    workers: Vec<Mutex<Option<VibeWorker>>>,
    rr: AtomicUsize,
    cache: Cache<String, Vec<f32>>,
    out_dim: usize,
}

impl OnnxVibeEncoder {
    pub fn load(model_dir: &Path, out_dim: usize) -> Result<Option<Self>> {
        Self::load_with_options(model_dir, out_dim, false)
    }

    pub fn load_with_options(
        model_dir: &Path,
        out_dim: usize,
        low_memory: bool,
    ) -> Result<Option<Self>> {
        let head_path = model_dir.join("vibe_head.onnx");
        let enc_path = if model_dir.join("vibe_encoder_int8.onnx").exists() {
            model_dir.join("vibe_encoder_int8.onnx")
        } else if model_dir.join("vibe_encoder_fp32.onnx").exists() {
            model_dir.join("vibe_encoder_fp32.onnx")
        } else {
            return Ok(None);
        };
        let tok_path = model_dir.join("tokenizer").join("tokenizer.json");
        if !head_path.exists() || !tok_path.exists() {
            return Ok(None);
        }

        if low_memory {
            // Lazy-load tokenizer and 1 compact ONNX session on first vibe query (0 MB at boot).
            return Ok(Some(Self {
                tok_path,
                enc_path,
                head_path,
                low_memory: true,
                tokenizer: Mutex::new(None),
                workers: vec![Mutex::new(None)],
                rr: AtomicUsize::new(0),
                cache: Cache::new(256),
                out_dim,
            }));
        }

        let mut tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| RecError::Onnx(format!("failed to load tokenizer: {e}")))?;
        let _ = tokenizer.with_truncation(Some(TruncationParams {
            max_length: 128,
            ..Default::default()
        }));

        let n_workers = 2usize;
        let mut workers = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            workers.push(Mutex::new(Some(build_worker(
                &enc_path, &head_path, false,
            )?)));
        }

        Ok(Some(Self {
            tok_path,
            enc_path,
            head_path,
            low_memory: false,
            tokenizer: Mutex::new(Some(tokenizer)),
            workers,
            rr: AtomicUsize::new(0),
            cache: Cache::new(4_096),
            out_dim,
        }))
    }

    pub fn encode(&self, text: &str) -> Result<Vec<f32>> {
        let cleaned = text.trim();
        if cleaned.is_empty() {
            return Ok(vec![0.0f32; self.out_dim]);
        }
        let cache_key = cleaned.to_lowercase();
        if let Some(hit) = self.cache.get(&cache_key) {
            return Ok(hit);
        }

        let prefixed = format!("query: {cleaned}");
        let (seq_len, input_ids, attention_mask) = if self.low_memory {
            // Ephemeral tokenizer so the 250k-vocab Unigram table (~300 MB) is freed immediately.
            let mut t = Tokenizer::from_file(&self.tok_path)
                .map_err(|e| RecError::Onnx(format!("failed to load tokenizer: {e}")))?;
            let _ = t.with_truncation(Some(TruncationParams {
                max_length: 128,
                ..Default::default()
            }));
            let enc = t
                .encode(prefixed, true)
                .map_err(|e| RecError::Onnx(format!("tokenize failed: {e}")))?;
            let seq_len = enc.get_ids().len();
            let input_ids: Vec<i64> = enc.get_ids().iter().map(|&id| id as i64).collect();
            let attention_mask: Vec<i64> = enc
                .get_attention_mask()
                .iter()
                .map(|&m| m as i64)
                .collect();
            (seq_len, input_ids, attention_mask)
        } else {
            let mut tok_guard = self.tokenizer.lock();
            if tok_guard.is_none() {
                let mut t = Tokenizer::from_file(&self.tok_path)
                    .map_err(|e| RecError::Onnx(format!("failed to load tokenizer: {e}")))?;
                let _ = t.with_truncation(Some(TruncationParams {
                    max_length: 128,
                    ..Default::default()
                }));
                *tok_guard = Some(t);
            }
            let enc = tok_guard
                .as_ref()
                .expect("initialized")
                .encode(prefixed, true)
                .map_err(|e| RecError::Onnx(format!("tokenize failed: {e}")))?;
            let seq_len = enc.get_ids().len();
            let input_ids: Vec<i64> = enc.get_ids().iter().map(|&id| id as i64).collect();
            let attention_mask: Vec<i64> = enc
                .get_attention_mask()
                .iter()
                .map(|&m| m as i64)
                .collect();
            (seq_len, input_ids, attention_mask)
        };

        let ids_t = Tensor::from_array(([1usize, seq_len], input_ids))
            .map_err(|e| RecError::Onnx(format!("input_ids tensor: {e}")))?;
        let mask_t = Tensor::from_array(([1usize, seq_len], attention_mask))
            .map_err(|e| RecError::Onnx(format!("attention_mask tensor: {e}")))?;

        let slot = self.rr.fetch_add(1, Ordering::Relaxed) % self.workers.len();
        let mut cf_emb: Vec<f32> = if self.low_memory {
            // Ephemeral session: build, run, and immediately drop (~650 MB freed right after encode).
            let mut worker = build_worker(&self.enc_path, &self.head_path, true)?;
            let text_emb: Vec<f32> = {
                let outputs = worker
                    .encoder
                    .run(ort::inputs![
                        "input_ids" => ids_t,
                        "attention_mask" => mask_t,
                    ])
                    .map_err(|e| RecError::Onnx(format!("vibe encoder run failed: {e}")))?;
                let (_, data) = outputs["text_emb"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| RecError::Onnx(format!("extract text_emb failed: {e}")))?;
                data.to_vec()
            };
            let text_dim = text_emb.len();
            let text_t = Tensor::from_array(([1usize, text_dim], text_emb))
                .map_err(|e| RecError::Onnx(format!("text_emb tensor: {e}")))?;
            let outputs = worker
                .head
                .run(ort::inputs!["text_emb" => text_t])
                .map_err(|e| RecError::Onnx(format!("vibe head run failed: {e}")))?;
            let (_, data) = outputs["cf_emb"]
                .try_extract_tensor::<f32>()
                .map_err(|e| RecError::Onnx(format!("extract cf_emb failed: {e}")))?;
            data.to_vec()
        } else {
            let mut w_guard = self.workers[slot].lock();
            if w_guard.is_none() {
                *w_guard = Some(build_worker(&self.enc_path, &self.head_path, false)?);
            }
            let worker = w_guard.as_mut().expect("initialized");
            let text_emb: Vec<f32> = {
                let outputs = worker
                    .encoder
                    .run(ort::inputs![
                        "input_ids" => ids_t,
                        "attention_mask" => mask_t,
                    ])
                    .map_err(|e| RecError::Onnx(format!("vibe encoder run failed: {e}")))?;
                let (_, data) = outputs["text_emb"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| RecError::Onnx(format!("extract text_emb failed: {e}")))?;
                data.to_vec()
            };
            let text_dim = text_emb.len();
            let text_t = Tensor::from_array(([1usize, text_dim], text_emb))
                .map_err(|e| RecError::Onnx(format!("text_emb tensor: {e}")))?;
            let outputs = worker
                .head
                .run(ort::inputs!["text_emb" => text_t])
                .map_err(|e| RecError::Onnx(format!("vibe head run failed: {e}")))?;
            let (_, data) = outputs["cf_emb"]
                .try_extract_tensor::<f32>()
                .map_err(|e| RecError::Onnx(format!("extract cf_emb failed: {e}")))?;
            data.to_vec()
        };

        l2_normalize_inplace(&mut cf_emb);
        self.cache.insert(cache_key, cf_emb.clone());
        if self.low_memory {
            trim_os_allocator();
        }
        Ok(cf_emb)
    }
}
