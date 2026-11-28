use crate::engine::OnnxLifecycle;
use crate::error::{RecError, Result};
use crate::math::l2_normalize_inplace;
use crate::trim_os_allocator;
use moka::sync::Cache;
use ort::session::{Session, builder::AutoDevicePolicy};
use ort::value::Tensor;
use parking_lot::Mutex;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use tokenizers::{Tokenizer, TruncationParams};

struct VibeWorker {
    encoder: Session,
    head: Session,
}

fn build_worker(
    enc_path: &Path,
    head_path: &Path,
    disable_memory_pattern: bool,
) -> Result<VibeWorker> {
    let env = crate::shared_ort_env()?;
    let mut enc_b = Session::builder(env)
        .map_err(|e| RecError::Onnx(format!("session builder: {e}")))?
        .with_auto_device(AutoDevicePolicy::PreferCPU)
        .map_err(|e| RecError::Onnx(format!("auto_device: {e}")))?
        .with_intra_threads(1)
        .map_err(|e| RecError::Onnx(format!("intra_threads: {e}")))?
        .with_inter_threads(1)
        .map_err(|e| RecError::Onnx(format!("inter_threads: {e}")))?;
    if disable_memory_pattern {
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
    if disable_memory_pattern {
        head_b = head_b
            .with_memory_pattern(false)
            .map_err(|e| RecError::Onnx(format!("memory_pattern: {e}")))?;
    }
    let head = head_b
        .commit_from_file(head_path)
        .map_err(|e| RecError::Onnx(format!("failed to load {}: {e}", head_path.display())))?;

    Ok(VibeWorker { encoder, head })
}

fn run_worker(
    worker: &mut VibeWorker,
    ids_t: Tensor<i64>,
    mask_t: Tensor<i64>,
) -> Result<Vec<f32>> {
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
    Ok(data.to_vec())
}

pub struct OnnxVibeEncoder {
    tok_path: PathBuf,
    enc_path: PathBuf,
    head_path: PathBuf,
    lifecycle: OnnxLifecycle,
    tokenizer: Mutex<Option<Tokenizer>>,
    workers: Vec<Mutex<Option<(VibeWorker, Instant)>>>,
    rr: AtomicUsize,
    cache: Cache<String, Vec<f32>>,
    out_dim: usize,
}

impl OnnxVibeEncoder {
    pub fn load(model_dir: &Path, out_dim: usize) -> Result<Option<Self>> {
        Self::load_with_lifecycle(model_dir, out_dim, OnnxLifecycle::Warm)
    }

    pub fn load_with_options(
        model_dir: &Path,
        out_dim: usize,
        low_memory: bool,
    ) -> Result<Option<Self>> {
        let lifecycle = if low_memory {
            OnnxLifecycle::Ephemeral
        } else {
            OnnxLifecycle::Warm
        };
        Self::load_with_lifecycle(model_dir, out_dim, lifecycle)
    }

    pub fn load_with_lifecycle(
        model_dir: &Path,
        out_dim: usize,
        lifecycle: OnnxLifecycle,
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

        match lifecycle {
            OnnxLifecycle::Ephemeral | OnnxLifecycle::IdleUnload(_) => Ok(Some(Self {
                tok_path,
                enc_path,
                head_path,
                lifecycle,
                tokenizer: Mutex::new(None),
                workers: vec![Mutex::new(None)],
                rr: AtomicUsize::new(0),
                cache: Cache::new(if matches!(lifecycle, OnnxLifecycle::Ephemeral) {
                    256
                } else {
                    1_024
                }),
                out_dim,
            })),
            OnnxLifecycle::Warm => {
                let mut tokenizer = Tokenizer::from_file(&tok_path)
                    .map_err(|e| RecError::Onnx(format!("failed to load tokenizer: {e}")))?;
                let _ = tokenizer.with_truncation(Some(TruncationParams {
                    max_length: 128,
                    ..Default::default()
                }));

                let n_workers = 2usize;
                let mut workers = Vec::with_capacity(n_workers);
                let now = Instant::now();
                for _ in 0..n_workers {
                    workers.push(Mutex::new(Some((
                        build_worker(&enc_path, &head_path, false)?,
                        now,
                    ))));
                }

                Ok(Some(Self {
                    tok_path,
                    enc_path,
                    head_path,
                    lifecycle,
                    tokenizer: Mutex::new(Some(tokenizer)),
                    workers,
                    rr: AtomicUsize::new(0),
                    cache: Cache::new(4_096),
                    out_dim,
                }))
            }
        }
    }

    /// Drop idle ONNX sessions when using `OnnxLifecycle::IdleUnload` and trim the OS allocator.
    pub fn evict_idle(&self) {
        let OnnxLifecycle::IdleUnload(ttl) = self.lifecycle else {
            return;
        };
        let mut evicted = false;
        for w in &self.workers {
            let mut guard = w.lock();
            if let Some((_, last_used)) = guard.as_ref()
                && last_used.elapsed() >= ttl
            {
                *guard = None;
                evicted = true;
            }
        }
        if evicted {
            let mut tok = self.tokenizer.lock();
            *tok = None;
            trim_os_allocator();
        }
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
        let ephemeral_tok = !matches!(self.lifecycle, OnnxLifecycle::Warm);
        let (seq_len, input_ids, attention_mask) = if ephemeral_tok {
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
            let attention_mask: Vec<i64> =
                enc.get_attention_mask().iter().map(|&m| m as i64).collect();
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
            let attention_mask: Vec<i64> =
                enc.get_attention_mask().iter().map(|&m| m as i64).collect();
            (seq_len, input_ids, attention_mask)
        };

        let ids_t = Tensor::from_array(([1usize, seq_len], input_ids))
            .map_err(|e| RecError::Onnx(format!("input_ids tensor: {e}")))?;
        let mask_t = Tensor::from_array(([1usize, seq_len], attention_mask))
            .map_err(|e| RecError::Onnx(format!("attention_mask tensor: {e}")))?;

        let slot = self.rr.fetch_add(1, Ordering::Relaxed) % self.workers.len();
        let mut cf_emb: Vec<f32> = match self.lifecycle {
            OnnxLifecycle::Ephemeral => {
                // Ephemeral session: build, run, and immediately drop (~650 MB freed right after encode).
                let mut worker = build_worker(&self.enc_path, &self.head_path, true)?;
                run_worker(&mut worker, ids_t, mask_t)?
            }
            OnnxLifecycle::IdleUnload(_) => {
                let mut w_guard = self.workers[slot].lock();
                if w_guard.is_none() {
                    *w_guard = Some((
                        build_worker(&self.enc_path, &self.head_path, true)?,
                        Instant::now(),
                    ));
                }
                let (worker, last_used) = w_guard.as_mut().expect("initialized");
                *last_used = Instant::now();
                run_worker(worker, ids_t, mask_t)?
            }
            OnnxLifecycle::Warm => {
                let mut w_guard = self.workers[slot].lock();
                if w_guard.is_none() {
                    *w_guard = Some((
                        build_worker(&self.enc_path, &self.head_path, false)?,
                        Instant::now(),
                    ));
                }
                let (worker, last_used) = w_guard.as_mut().expect("initialized");
                *last_used = Instant::now();
                run_worker(worker, ids_t, mask_t)?
            }
        };

        l2_normalize_inplace(&mut cf_emb);
        self.cache.insert(cache_key, cf_emb.clone());
        if matches!(self.lifecycle, OnnxLifecycle::Ephemeral) {
            trim_os_allocator();
        }
        Ok(cf_emb)
    }
}
