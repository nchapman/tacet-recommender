use crate::engine::OnnxLifecycle;
use crate::error::{RecError, Result};
use crate::math::l2_normalize_inplace;
use crate::trim_os_allocator;
use ort::session::{Session, builder::AutoDevicePolicy};
use ort::value::Tensor;
use parking_lot::Mutex;
use regex::Regex;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::Instant;

#[derive(Debug, Deserialize)]
struct AcaRecMeta {
    content_dim: usize,
    cf_dim: usize,
    #[serde(default = "default_max_ctx")]
    max_ctx: usize,
    genre_vocab: Vec<String>,
}

fn default_max_ctx() -> usize {
    20
}

pub struct ContentRecord<'a> {
    pub title: &'a str,
    pub genres: &'a [String],
    pub duration_ms: Option<f64>,
    pub explicit: bool,
    pub release_year: Option<i32>,
    pub audio_features: Option<&'a HashMap<String, f64>>,
}

static RE_REMIX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:remix|mix|edit|vip|dub|rework|bootleg)\b").unwrap());
static RE_LIVE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:live|concert|unplugged|session|bbc|peel|kexp)\b").unwrap()
});
static RE_ACOUSTIC: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:acoustic|stripped|piano\s+version)\b").unwrap());
static RE_INSTRUMENTAL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:instrumental|karaoke)\b").unwrap());
static RE_FEAT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:feat\.?|ft\.?|featuring|with)\b").unwrap());
static RE_REMASTER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:remaster(?:ed)?|anniversary|deluxe|mono|stereo)\b").unwrap()
});

fn build_acarec_session(onnx_path: &Path, low_memory: bool) -> Result<Session> {
    let env = crate::shared_ort_env()?;
    let mut b = Session::builder(env)
        .map_err(|e| RecError::Onnx(format!("session builder: {e}")))?
        .with_auto_device(AutoDevicePolicy::PreferCPU)
        .map_err(|e| RecError::Onnx(format!("auto_device: {e}")))?
        .with_intra_threads(1)
        .map_err(|e| RecError::Onnx(format!("intra_threads: {e}")))?
        .with_inter_threads(1)
        .map_err(|e| RecError::Onnx(format!("inter_threads: {e}")))?;
    if low_memory {
        b = b
            .with_memory_pattern(false)
            .map_err(|e| RecError::Onnx(format!("memory_pattern: {e}")))?;
    }
    b.commit_from_file(onnx_path)
        .map_err(|e| RecError::Onnx(format!("failed to load {}: {e}", onnx_path.display())))
}

pub struct OnnxAcaRecEncoder {
    onnx_path: PathBuf,
    lifecycle: OnnxLifecycle,
    session: Mutex<Option<(Session, Instant)>>,
    genre_to_idx: HashMap<String, usize>,
    pub content_dim: usize,
    pub cf_dim: usize,
    pub max_ctx: usize,
}

impl OnnxAcaRecEncoder {
    pub fn load(model_dir: &Path) -> Result<Option<Self>> {
        Self::load_with_lifecycle(model_dir, OnnxLifecycle::Warm)
    }

    pub fn load_with_options(model_dir: &Path, low_memory: bool) -> Result<Option<Self>> {
        let lifecycle = if low_memory {
            OnnxLifecycle::Ephemeral
        } else {
            OnnxLifecycle::Warm
        };
        Self::load_with_lifecycle(model_dir, lifecycle)
    }

    pub fn load_with_lifecycle(model_dir: &Path, lifecycle: OnnxLifecycle) -> Result<Option<Self>> {
        let onnx_path = model_dir.join("acarec_audio.onnx");
        let meta_path = model_dir.join("acarec_meta.json");
        if !onnx_path.exists() || !meta_path.exists() {
            return Ok(None);
        }
        let meta: AcaRecMeta = serde_json::from_str(&std::fs::read_to_string(&meta_path)?)?;
        let genre_to_idx: HashMap<String, usize> = meta
            .genre_vocab
            .iter()
            .enumerate()
            .map(|(i, g)| (g.to_lowercase(), i))
            .collect();

        let session = match lifecycle {
            OnnxLifecycle::Warm => Some((build_acarec_session(&onnx_path, false)?, Instant::now())),
            OnnxLifecycle::Ephemeral | OnnxLifecycle::IdleUnload(_) => None,
        };

        Ok(Some(Self {
            onnx_path,
            lifecycle,
            session: Mutex::new(session),
            genre_to_idx,
            content_dim: meta.content_dim,
            cf_dim: meta.cf_dim,
            max_ctx: meta.max_ctx,
        }))
    }

    pub fn evict_idle(&self) {
        let OnnxLifecycle::IdleUnload(ttl) = self.lifecycle else {
            return;
        };
        let mut guard = self.session.lock();
        if let Some((_, last_used)) = guard.as_ref()
            && last_used.elapsed() >= ttl
        {
            *guard = None;
            trim_os_allocator();
        }
    }

    /// Exact match with `build_audio_and_metadata_features` in `src/music_rec/models/acarec.py`.
    pub fn build_features(&self, rec: &ContentRecord<'_>) -> Vec<f32> {
        let n_genres = self.genre_to_idx.len();
        let base_dim = n_genres + 9;
        let mut out = vec![0.0f32; self.content_dim];

        for g in rec.genres {
            if let Some(&idx) = self.genre_to_idx.get(&g.to_lowercase())
                && idx < n_genres
            {
                out[idx] = 1.0;
            }
        }

        let title = rec.title;
        if RE_REMIX.is_match(title) {
            out[n_genres] = 1.0;
        }
        if RE_LIVE.is_match(title) {
            out[n_genres + 1] = 1.0;
        }
        if RE_ACOUSTIC.is_match(title) {
            out[n_genres + 2] = 1.0;
        }
        if RE_INSTRUMENTAL.is_match(title) {
            out[n_genres + 3] = 1.0;
        }
        if RE_FEAT.is_match(title) {
            out[n_genres + 4] = 1.0;
        }
        if RE_REMASTER.is_match(title) {
            out[n_genres + 5] = 1.0;
        }

        let dur_s = rec
            .duration_ms
            .map(|ms| (ms / 1000.0).max(10.0))
            .unwrap_or(210.0);
        out[n_genres + 6] = ((dur_s.ln() - 210.0f64.ln()) / 0.5) as f32;
        out[n_genres + 7] = if rec.explicit { 1.0 } else { 0.0 };
        out[n_genres + 8] = rec
            .release_year
            .map(|y| ((y as f64 - 2010.0) / 15.0) as f32)
            .unwrap_or(0.0);

        if let Some(af) = rec.audio_features
            && !af.is_empty()
            && base_dim + 12 <= self.content_dim
        {
            let get = |k: &str, def: f64| af.get(k).copied().unwrap_or(def);
            out[base_dim] = get("danceability", 0.5) as f32;
            out[base_dim + 1] = get("energy", 0.5) as f32;
            out[base_dim + 2] = ((get("loudness", -10.0) + 10.0) / 10.0) as f32;
            out[base_dim + 3] = get("speechiness", 0.05) as f32;
            out[base_dim + 4] = get("acousticness", 0.2) as f32;
            out[base_dim + 5] = get("instrumentalness", 0.0) as f32;
            out[base_dim + 6] = get("liveness", 0.15) as f32;
            out[base_dim + 7] = get("valence", 0.5) as f32;
            out[base_dim + 8] = ((get("tempo", 120.0) - 120.0) / 35.0) as f32;
            out[base_dim + 9] = (get("key", 0.0) / 11.0) as f32;
            out[base_dim + 10] = get("mode", 0.0) as f32;
            out[base_dim + 11] = 1.0;
        }
        out
    }

    pub fn predict(
        &self,
        target: &ContentRecord<'_>,
        ctx_records: &[ContentRecord<'_>],
        ctx_embeddings: &[Vec<f32>],
    ) -> Result<Vec<f32>> {
        let k = ctx_records
            .len()
            .min(ctx_embeddings.len())
            .min(self.max_ctx);
        if k == 0 {
            return Err(RecError::InvalidRequest(
                "ACARec requires at least 1 context track".into(),
            ));
        }

        let target_x = self.build_features(target);
        let mut ctx_x = vec![0.0f32; self.max_ctx * self.content_dim];
        let mut ctx_emb = vec![0.0f32; self.max_ctx * self.cf_dim];
        let mut ctx_mask = vec![false; self.max_ctx];

        for i in 0..k {
            let f = self.build_features(&ctx_records[i]);
            ctx_x[i * self.content_dim..(i + 1) * self.content_dim].copy_from_slice(&f);
            ctx_emb[i * self.cf_dim..(i + 1) * self.cf_dim]
                .copy_from_slice(&ctx_embeddings[i][..self.cf_dim]);
            ctx_mask[i] = true;
        }

        let tx_t = Tensor::from_array(([1usize, self.content_dim], target_x))
            .map_err(|e| RecError::Onnx(format!("target_x tensor: {e}")))?;
        let cx_t = Tensor::from_array(([1usize, self.max_ctx, self.content_dim], ctx_x))
            .map_err(|e| RecError::Onnx(format!("ctx_x tensor: {e}")))?;
        let ce_t = Tensor::from_array(([1usize, self.max_ctx, self.cf_dim], ctx_emb))
            .map_err(|e| RecError::Onnx(format!("ctx_emb tensor: {e}")))?;
        let cm_t = Tensor::from_array(([1usize, self.max_ctx], ctx_mask))
            .map_err(|e| RecError::Onnx(format!("ctx_mask tensor: {e}")))?;

        let mut pred: Vec<f32> = match self.lifecycle {
            OnnxLifecycle::Ephemeral => {
                let mut sess = build_acarec_session(&self.onnx_path, true)?;
                let outputs = sess
                    .run(ort::inputs![
                        "target_x" => tx_t,
                        "ctx_x" => cx_t,
                        "ctx_emb" => ce_t,
                        "ctx_mask" => cm_t,
                    ])
                    .map_err(|e| RecError::Onnx(format!("acarec run failed: {e}")))?;
                let (_, data) = outputs["pred_emb"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| RecError::Onnx(format!("extract pred_emb failed: {e}")))?;
                data.to_vec()
            }
            OnnxLifecycle::IdleUnload(_) | OnnxLifecycle::Warm => {
                let disable_pattern = matches!(self.lifecycle, OnnxLifecycle::IdleUnload(_));
                let mut guard = self.session.lock();
                if guard.is_none() {
                    *guard = Some((
                        build_acarec_session(&self.onnx_path, disable_pattern)?,
                        Instant::now(),
                    ));
                }
                let (sess, last_used) = guard.as_mut().expect("initialized");
                *last_used = Instant::now();
                let outputs = sess
                    .run(ort::inputs![
                        "target_x" => tx_t,
                        "ctx_x" => cx_t,
                        "ctx_emb" => ce_t,
                        "ctx_mask" => cm_t,
                    ])
                    .map_err(|e| RecError::Onnx(format!("acarec run failed: {e}")))?;
                let (_, data) = outputs["pred_emb"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| RecError::Onnx(format!("extract pred_emb failed: {e}")))?;
                data.to_vec()
            }
        };

        l2_normalize_inplace(&mut pred);
        if matches!(self.lifecycle, OnnxLifecycle::Ephemeral) {
            trim_os_allocator();
        }
        Ok(pred)
    }
}
