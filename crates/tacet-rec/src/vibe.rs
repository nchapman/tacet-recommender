use crate::error::{RecError, Result};
use crate::math::l2_normalize_inplace;
use moka::sync::Cache;
use ort::session::{Session, builder::AutoDevicePolicy};
use ort::value::Tensor;
use parking_lot::Mutex;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokenizers::{Tokenizer, TruncationParams};

struct VibeWorker {
    encoder: Session,
    head: Session,
}

pub struct OnnxVibeEncoder {
    tokenizer: Tokenizer,
    workers: Vec<Mutex<VibeWorker>>,
    rr: AtomicUsize,
    cache: Cache<String, Vec<f32>>,
    out_dim: usize,
}

impl OnnxVibeEncoder {
    pub fn load(model_dir: &Path, out_dim: usize) -> Result<Option<Self>> {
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

        let mut tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| RecError::Onnx(format!("failed to load tokenizer: {e}")))?;
        let _ = tokenizer.with_truncation(Some(TruncationParams {
            max_length: 128,
            ..Default::default()
        }));

        let env = crate::shared_ort_env()?;
        let n_workers = 2usize;
        let mut workers = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let encoder = Session::builder(env)
                .map_err(|e| RecError::Onnx(format!("session builder: {e}")))?
                .with_auto_device(AutoDevicePolicy::PreferCPU)
                .map_err(|e| RecError::Onnx(format!("auto_device: {e}")))?
                .with_intra_threads(1)
                .map_err(|e| RecError::Onnx(format!("intra_threads: {e}")))?
                .with_inter_threads(1)
                .map_err(|e| RecError::Onnx(format!("inter_threads: {e}")))?
                .commit_from_file(&enc_path)
                .map_err(|e| {
                    RecError::Onnx(format!("failed to load {}: {e}", enc_path.display()))
                })?;

            let head = Session::builder(env)
                .map_err(|e| RecError::Onnx(format!("session builder: {e}")))?
                .with_auto_device(AutoDevicePolicy::PreferCPU)
                .map_err(|e| RecError::Onnx(format!("auto_device: {e}")))?
                .with_intra_threads(1)
                .map_err(|e| RecError::Onnx(format!("intra_threads: {e}")))?
                .with_inter_threads(1)
                .map_err(|e| RecError::Onnx(format!("inter_threads: {e}")))?
                .commit_from_file(&head_path)
                .map_err(|e| {
                    RecError::Onnx(format!("failed to load {}: {e}", head_path.display()))
                })?;

            workers.push(Mutex::new(VibeWorker { encoder, head }));
        }

        Ok(Some(Self {
            tokenizer,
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
        let enc = self
            .tokenizer
            .encode(prefixed, true)
            .map_err(|e| RecError::Onnx(format!("tokenize failed: {e}")))?;
        let seq_len = enc.get_ids().len();
        let input_ids: Vec<i64> = enc.get_ids().iter().map(|&id| id as i64).collect();
        let attention_mask: Vec<i64> = enc
            .get_attention_mask()
            .iter()
            .map(|&m| m as i64)
            .collect();

        let ids_t = Tensor::from_array(([1usize, seq_len], input_ids))
            .map_err(|e| RecError::Onnx(format!("input_ids tensor: {e}")))?;
        let mask_t = Tensor::from_array(([1usize, seq_len], attention_mask))
            .map_err(|e| RecError::Onnx(format!("attention_mask tensor: {e}")))?;

        let slot = self.rr.fetch_add(1, Ordering::Relaxed) % self.workers.len();
        let mut cf_emb: Vec<f32> = {
            let mut worker = self.workers[slot].lock();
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
        Ok(cf_emb)
    }
}
