use crate::acarec::{ContentRecord, OnnxAcaRecEncoder};
use crate::ann::BinaryHnswIndex;
use crate::embeddings::EmbeddingTable;
use crate::error::{RecError, Result};
use crate::hygiene::{
    ArtistGraphRules, clean_album_display_title, fold_ascii, has_worship_genres,
    is_compilation_or_archival, is_live_variant, is_non_music_title, is_placeholder_name,
    is_religious_mood, musicology_overlap, norm_isrc, normalize_title_stem,
    parse_mood_decade_range,
};
use crate::ids::EntityIdTable;
use crate::math::{dot_f32, l2_normalize_inplace};
use crate::npy::MmapNpy;
use crate::profile::{profile_affinity_from_sims, spherical_kmeans};
use crate::search::SearchIndex;
use crate::sqlite::MetadataStore;
use crate::types::{
    ArtistItem, ArtistRecommendOptions, ArtistRecommendationResponse, ArtistRef,
    BuildProfileOptions, BuildProfileResponse, BundleStats, ColdRecordingSeed, GenreCount,
    ProfileCenter, RecordingItem, RecordingRecommendOptions, RecordingRecommendationResponse,
    ReleaseGroupItem, ReleaseGroupRecommendOptions, ReleaseGroupRecommendationResponse,
    RerankArtistsResponse, RerankOptions, RerankRecordingsResponse, RerankReleaseGroupsResponse,
    ResolveQuery, ResolveResponse, ResolveResultItem, ResolvedSeedInfo, SearchEntityType,
    SearchItem, SearchResponse, SeedSpec, SeedType, TasteProfile, UnresolvedSeed,
};
use crate::vibe::OnnxVibeEncoder;
use serde::Deserialize;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

#[derive(Debug, Deserialize)]
struct ModelMetaFile {
    #[serde(default = "default_version")]
    model_version: String,
    #[serde(default)]
    storage_format: String,
}

fn default_version() -> String {
    "0.8.4".to_string()
}

struct ResolvedSeed {
    vector: Vec<f32>,
    weight: f32,
    basis: String,
    exclude_track_id: Option<String>,
    resolved_entity_id: Option<String>,
    seed_type: SeedType,
    raw_value: String,
}

const BG_SAMPLE_SIZE: usize = 512;

fn deterministic_sample_indices(len: usize, max_samples: usize) -> Vec<usize> {
    if len <= max_samples {
        return (0..len).collect();
    }
    (0..max_samples).map(|i| (i * len) / max_samples).collect()
}

/// Embedding table selector for low-level row-index scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EntityTable {
    Recording,
    ReleaseGroup,
    Artist,
    Genre,
}

/// Lifecycle policy for optional ONNX encoders (Vibe and ACARec).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnnxLifecycle {
    /// Keep ONNX sessions and tokenizer resident in RAM (lowest latency, highest RAM).
    Warm,
    /// Build ONNX sessions and tokenizer per query and free immediately (lowest idle/peak RAM).
    Ephemeral,
    /// Lazy-load on first query and free via `evict_idle_onnx()` after `Duration` without use.
    IdleUnload(std::time::Duration),
}

/// Resolved positive/negative query representation reusable across multiple table scoring calls.
pub struct ResolvedQuery {
    pub query_vector: Vec<f32>,
    pub resolved_seeds: Vec<ResolvedSeedInfo>,
    pub unresolved_seeds: Vec<UnresolvedSeed>,
    pos: Vec<ResolvedSeed>,
    neg: Vec<ResolvedSeed>,
}

impl ResolvedQuery {
    pub fn basis(&self) -> String {
        if self.resolved_seeds.len() == 1 {
            self.resolved_seeds[0].basis.clone()
        } else if !self.resolved_seeds.is_empty() {
            "multi_seed".to_string()
        } else {
            "none".to_string()
        }
    }
}

/// Exact candidate scores alongside query-specific background distribution statistics
/// computed on a fixed 512-row sample of the same table.
#[derive(Debug, Clone)]
pub struct TableRowScores {
    pub scores: Vec<f32>,
    pub bg_mean: f32,
    pub bg_std: f32,
}

pub struct RecommenderEngine {
    pub model_version: String,
    pub storage_format: String,
    pub dim: usize,

    track_ids: Arc<EntityIdTable>,
    album_ids: Arc<EntityIdTable>,
    album_lp_ids: Vec<String>,
    artist_ids: Arc<EntityIdTable>,
    genre_ids: Vec<String>,

    genre_to_idx: HashMap<String, usize>,
    album_lp_to_main_idx: Vec<Option<usize>>,

    track_emb: EmbeddingTable,
    album_emb: EmbeddingTable,
    artist_emb: EmbeddingTable,
    genre_emb: EmbeddingTable,

    bg_track_idxs: Vec<usize>,
    bg_album_idxs: Vec<usize>,
    bg_artist_idxs: Vec<usize>,
    bg_genre_idxs: Vec<usize>,

    track_ann: BinaryHnswIndex,
    album_lp_ann: BinaryHnswIndex,
    artist_ann: BinaryHnswIndex,

    metadata: MetadataStore,
    artist_graph: ArtistGraphRules,
    genre_counts: HashMap<String, u64>,
    vibe: Option<OnnxVibeEncoder>,
    acarec: Option<OnnxAcaRecEncoder>,
    search_index: Arc<OnceLock<SearchIndex>>,
    search_indexing: Arc<AtomicBool>,
}

/// Options controlling memory vs throughput tradeoffs when loading a bundle.
#[derive(Debug, Clone, Default)]
pub struct LoadOptions {
    /// Preset for low-RAM hosts: defaults to no SearchIndex, SQLite mmap disabled,
    /// compact metadata caches, and ephemeral ONNX sessions unless overridden below.
    pub low_memory: bool,
    /// Override whether to build the in-memory catalog autocomplete `SearchIndex`.
    /// Defaults to `!low_memory`.
    pub build_search_index: Option<bool>,
    /// Override SQLite `PRAGMA mmap_size` in bytes. Defaults to `0` if `low_memory`, else `256 MiB`.
    pub sqlite_mmap_bytes: Option<u64>,
    /// Override ONNX session lifecycle for Vibe & ACARec.
    /// Defaults to `Ephemeral` if `low_memory`, else `Warm`.
    pub onnx_lifecycle: Option<OnnxLifecycle>,
}

impl LoadOptions {
    /// Embedded preset: disables the unused autocomplete `SearchIndex`, keeps compact
    /// SQLite caches without mmap, and uses the supplied ONNX lifecycle.
    pub fn embedded(onnx_lifecycle: OnnxLifecycle) -> Self {
        Self {
            low_memory: true,
            build_search_index: Some(false),
            sqlite_mmap_bytes: Some(0),
            onnx_lifecycle: Some(onnx_lifecycle),
        }
    }
}

impl RecommenderEngine {
    /// Load a compact `0.8.4-full` / `0.8.4-lite` / `0.8.4-mini` bundle (accepts either bundle root or `model/` dir).
    pub fn load(bundle_path: &Path) -> Result<Self> {
        Self::load_with_options(bundle_path, &LoadOptions::default())
    }

    /// Load a compact bundle with explicit memory/throughput options.
    pub fn load_with_options(bundle_path: &Path, opts: &LoadOptions) -> Result<Self> {
        let low_mem = opts.low_memory;
        let build_search = opts.build_search_index.unwrap_or(!low_mem);
        let sqlite_mmap =
            opts.sqlite_mmap_bytes
                .unwrap_or(if low_mem { 0 } else { 256 * 1024 * 1024 });
        let onnx_lifecycle = opts.onnx_lifecycle.unwrap_or(if low_mem {
            OnnxLifecycle::Ephemeral
        } else {
            OnnxLifecycle::Warm
        });
        let model_dir = if bundle_path.join("metadata.sqlite").exists() {
            bundle_path.to_path_buf()
        } else if bundle_path.join("model").join("metadata.sqlite").exists() {
            bundle_path.join("model")
        } else {
            return Err(RecError::Bundle(format!(
                "metadata.sqlite not found in {}",
                bundle_path.display()
            )));
        };

        let meta: ModelMetaFile =
            serde_json::from_str(&std::fs::read_to_string(model_dir.join("model_meta.json"))?)?;

        let track_ids_raw: Vec<String> =
            serde_json::from_str(&std::fs::read_to_string(model_dir.join("track_ids.json"))?)?;
        let album_ids_raw: Vec<String> =
            serde_json::from_str(&std::fs::read_to_string(model_dir.join("album_ids.json"))?)?;
        let album_lp_ids: Vec<String> = serde_json::from_str(&std::fs::read_to_string(
            model_dir.join("album_lp_ids.json"),
        )?)?;
        let artist_ids_raw: Vec<String> =
            serde_json::from_str(&std::fs::read_to_string(model_dir.join("artist_ids.json"))?)?;
        let genre_ids: Vec<String> =
            serde_json::from_str(&std::fs::read_to_string(model_dir.join("genre_ids.json"))?)?;

        let track_ids = Arc::new(EntityIdTable::from_strings(track_ids_raw));
        let album_ids = Arc::new(EntityIdTable::from_strings(album_ids_raw));
        let artist_ids = Arc::new(EntityIdTable::from_strings(artist_ids_raw));
        let genre_to_idx: HashMap<String, usize> = genre_ids
            .iter()
            .enumerate()
            .map(|(i, g)| (g.to_lowercase(), i))
            .collect();
        let album_lp_to_main_idx: Vec<Option<usize>> = album_lp_ids
            .iter()
            .map(|id| album_ids.get_index(id))
            .collect();

        let signs_path = model_dir.join("rht_signs.npy");
        let signs = MmapNpy::open(&signs_path)?.to_f32_vec()?;

        let track_emb = EmbeddingTable::load(&model_dir, "track", Some(&signs))?;
        let album_emb = EmbeddingTable::load(&model_dir, "album", Some(&signs))?;
        let artist_emb = EmbeddingTable::load(&model_dir, "artist", Some(&signs))?;
        let genre_emb = EmbeddingTable::load(&model_dir, "genre", None)?;
        let dim = track_emb.dim();

        let bg_track_idxs = deterministic_sample_indices(track_ids.len(), BG_SAMPLE_SIZE);
        let bg_album_idxs = deterministic_sample_indices(album_ids.len(), BG_SAMPLE_SIZE);
        let bg_artist_idxs = deterministic_sample_indices(artist_ids.len(), BG_SAMPLE_SIZE);
        let bg_genre_idxs = deterministic_sample_indices(genre_ids.len(), genre_ids.len().max(1));

        let track_ann =
            BinaryHnswIndex::view(&model_dir.join("tracks_b1.usearch"), &signs, 2, 400)?;
        let album_lp_ann =
            BinaryHnswIndex::view(&model_dir.join("albums_lp_b1.usearch"), &signs, 2, 400)?;
        let artist_ann =
            BinaryHnswIndex::view(&model_dir.join("artists_b1.usearch"), &signs, 2, 400)?;

        let metadata = MetadataStore::open_with_config(
            &model_dir.join("metadata.sqlite"),
            sqlite_mmap,
            low_mem,
        )?;
        let artist_graph = ArtistGraphRules::load(&model_dir.join("artist_graph.json"));
        let genre_counts = metadata.get_genre_counts();

        let vibe = match OnnxVibeEncoder::load_with_lifecycle(&model_dir, dim, onnx_lifecycle) {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!("Skipping ONNX Vibe encoder: {e}");
                None
            }
        };
        let acarec = match OnnxAcaRecEncoder::load_with_lifecycle(&model_dir, onnx_lifecycle) {
            Ok(a) => a,
            Err(e) => {
                tracing::warn!("Skipping ONNX ACARec encoder: {e}");
                None
            }
        };

        let search_index = Arc::new(OnceLock::new());
        let search_indexing = Arc::new(AtomicBool::new(build_search));
        if build_search {
            let db_path = metadata.db_path().to_path_buf();
            let t_ids = Arc::clone(&track_ids);
            let a_ids = Arc::clone(&album_ids);
            let ar_ids = Arc::clone(&artist_ids);
            let slot = Arc::clone(&search_index);
            let flag = Arc::clone(&search_indexing);
            std::thread::Builder::new()
                .name("tacet-search-index".into())
                .spawn(move || {
                    match SearchIndex::build(&db_path, &t_ids, &a_ids, &ar_ids) {
                        Ok(idx) => {
                            let (na, nrg, nr) = idx.stats();
                            let _ = slot.set(idx);
                            tracing::info!(
                                "Search index ready: {} artists, {} release groups, {} recordings",
                                na,
                                nrg,
                                nr
                            );
                        }
                        Err(e) => {
                            tracing::warn!("Failed to build search index: {e}");
                        }
                    }
                    flag.store(false, Ordering::Release);
                })
                .ok();
        }

        Ok(Self {
            model_version: meta.model_version,
            storage_format: meta.storage_format,
            dim,
            track_ids,
            album_ids,
            album_lp_ids,
            artist_ids,
            genre_ids,
            genre_to_idx,
            album_lp_to_main_idx,
            track_emb,
            album_emb,
            artist_emb,
            genre_emb,
            bg_track_idxs,
            bg_album_idxs,
            bg_artist_idxs,
            bg_genre_idxs,
            track_ann,
            album_lp_ann,
            artist_ann,
            metadata,
            artist_graph,
            genre_counts,
            vibe,
            acarec,
            search_index,
            search_indexing,
        })
    }

    /// Block until the background search index finishes building (useful in tests/CLI).
    pub fn wait_search_index(&self) {
        while self.search_indexing.load(Ordering::Acquire) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// Search artists, release groups, or recordings for autocomplete.
    pub fn search(
        &self,
        entity_type: SearchEntityType,
        query: &str,
        limit: usize,
    ) -> SearchResponse {
        let lim = limit.clamp(1, 20);
        let trimmed = query.trim();
        let indexing = self.search_indexing.load(Ordering::Acquire);

        if trimmed.len() < 2 {
            return SearchResponse {
                entity_type,
                query: trimmed.to_string(),
                indexing,
                items: Vec::new(),
            };
        }

        let Some(idx) = self.search_index.get() else {
            // Instant B-tree fallback for artists while warming up or in --low-memory mode.
            let items = if entity_type == SearchEntityType::Artist {
                let folded = fold_ascii(trimmed);
                let mut seen = HashSet::new();
                let mut scored: Vec<(i64, SearchItem)> = self
                    .metadata
                    .search_artist_names_prefix(&folded, lim * 4)
                    .into_iter()
                    .filter(|id| seen.insert(id.clone()))
                    .filter_map(|id| {
                        let am = self.metadata.get_artist(&id)?;
                        let pop = am.popularity.unwrap_or(0);
                        Some((
                            pop,
                            SearchItem::Artist {
                                artist_mbid: id,
                                name: am.name.clone(),
                                genres: am.genres.iter().take(3).cloned().collect(),
                                popularity: pop,
                            },
                        ))
                    })
                    .collect();
                scored.sort_by_key(|a| std::cmp::Reverse(a.0));
                scored.truncate(lim);
                scored.into_iter().map(|(_, item)| item).collect()
            } else {
                Vec::new()
            };
            return SearchResponse {
                entity_type,
                query: trimmed.to_string(),
                indexing,
                items,
            };
        };

        let items = match entity_type {
            SearchEntityType::Artist => idx
                .search_artists(trimmed, lim)
                .into_iter()
                .filter_map(|i| {
                    let id = self.artist_ids.get_id(i as usize);
                    let am = self.metadata.get_artist(&id)?;
                    Some(SearchItem::Artist {
                        artist_mbid: id,
                        name: am.name.clone(),
                        genres: am.genres.iter().take(3).cloned().collect(),
                        popularity: am.popularity.unwrap_or(0),
                    })
                })
                .collect(),
            SearchEntityType::ReleaseGroup => idx
                .search_release_groups(trimmed, lim)
                .into_iter()
                .filter_map(|i| {
                    let id = self.album_ids.get_id(i as usize);
                    let am = self.metadata.get_album(&id)?;
                    Some(SearchItem::ReleaseGroup {
                        release_group_mbid: id,
                        title: clean_album_display_title(&am.title),
                        artist: am.artist.clone(),
                        release_year: am.release_year,
                        primary_type: am.album_type.clone(),
                        popularity: am.popularity.unwrap_or(0),
                    })
                })
                .collect(),
            SearchEntityType::Recording => idx
                .search_recordings(trimmed, lim)
                .into_iter()
                .filter_map(|i| {
                    let id = self.track_ids.get_id(i as usize);
                    let tm = self.metadata.get_track(&id)?;
                    Some(SearchItem::Recording {
                        recording_mbid: id,
                        title: tm.title.clone(),
                        artists: tm.artist_names.clone(),
                        release_group_title: tm.album_title.clone(),
                        popularity: tm.popularity,
                    })
                })
                .collect(),
        };

        SearchResponse {
            entity_type,
            query: trimmed.to_string(),
            indexing: false,
            items,
        }
    }

    /// Return metadata and entity counts for the loaded bundle.
    pub fn stats(&self) -> BundleStats {
        BundleStats {
            model_version: self.model_version.clone(),
            storage_format: self.storage_format.clone(),
            dim: self.dim,
            recordings: self.track_ids.len(),
            release_groups: self.album_ids.len(),
            studio_release_groups: self.album_lp_ids.len(),
            artists: self.artist_ids.len(),
            genres: self.genre_ids.len(),
            vibe_loaded: self.vibe.is_some(),
            acarec_loaded: self.acarec.is_some(),
        }
    }

    /// List all supported genre tags sorted by recording count descending.
    pub fn list_genres(&self) -> Vec<GenreCount> {
        let mut out: Vec<GenreCount> = self
            .genre_ids
            .iter()
            .map(|g| GenreCount {
                genre: g.clone(),
                recording_count: self
                    .genre_counts
                    .get(&g.to_lowercase())
                    .copied()
                    .unwrap_or(0),
            })
            .collect();
        out.sort_by(|a, b| {
            b.recording_count
                .cmp(&a.recording_count)
                .then_with(|| a.genre.cmp(&b.genre))
        });
        out
    }

    /// Returns `true` if the natural-language Vibe ONNX encoder is available.
    pub fn has_vibe(&self) -> bool {
        self.vibe.is_some()
    }

    /// Returns `true` if the ACARec cold-start audio projection model is available.
    pub fn has_acarec(&self) -> bool {
        self.acarec.is_some()
    }

    /// Encode a natural-language mood/vibe prompt into an L2-normalized embedding vector.
    pub fn encode_vibe(&self, text: &str) -> Result<Vec<f32>> {
        let vibe = self
            .vibe
            .as_ref()
            .ok_or_else(|| RecError::Bundle("Vibe ONNX encoder not loaded".into()))?;
        vibe.encode(text)
    }

    pub fn track_embedding(&self, idx: usize) -> Vec<f32> {
        if idx >= self.track_ids.len() {
            return vec![0.0; self.dim];
        }
        self.track_emb.get_row(idx)
    }

    pub fn album_embedding(&self, idx: usize) -> Vec<f32> {
        if idx >= self.album_ids.len() {
            return vec![0.0; self.dim];
        }
        self.album_emb.get_row(idx)
    }

    pub fn artist_embedding(&self, idx: usize) -> Vec<f32> {
        if idx >= self.artist_ids.len() {
            return vec![0.0; self.dim];
        }
        self.artist_emb.get_row(idx)
    }

    /// Exact dot products of `q_vec` against a subset of album rows (zero-filled for OOB rows).
    pub fn album_dot_subset(&self, idxs: &[usize], q_vec: &[f32]) -> Vec<f32> {
        self._entity_dot_subset(&self.album_emb, self.album_ids.len(), idxs, q_vec)
    }

    /// Exact dot products of `q_vec` against a subset of artist rows (zero-filled for OOB rows).
    pub fn artist_dot_subset(&self, idxs: &[usize], q_vec: &[f32]) -> Vec<f32> {
        self._entity_dot_subset(&self.artist_emb, self.artist_ids.len(), idxs, q_vec)
    }

    fn _entity_dot_subset(
        &self,
        table: &EmbeddingTable,
        max_len: usize,
        idxs: &[usize],
        q_vec: &[f32],
    ) -> Vec<f32> {
        if q_vec.len() != self.dim {
            return vec![0.0; idxs.len()];
        }
        let mut valid_pos = Vec::with_capacity(idxs.len());
        let mut valid_idxs = Vec::with_capacity(idxs.len());
        for (pos, &idx) in idxs.iter().enumerate() {
            if idx < max_len {
                valid_pos.push(pos);
                valid_idxs.push(idx);
            }
        }
        if valid_idxs.len() == idxs.len() {
            return table.dot_subset(idxs, q_vec);
        }
        let mut out = vec![0.0; idxs.len()];
        if !valid_idxs.is_empty() {
            let dots = table.dot_subset(&valid_idxs, q_vec);
            for (pos, score) in valid_pos.into_iter().zip(dots) {
                out[pos] = score;
            }
        }
        out
    }

    pub fn genre_embedding(&self, idx: usize) -> Vec<f32> {
        if idx >= self.genre_ids.len() {
            return vec![0.0; self.dim];
        }
        self.genre_emb.get_row(idx)
    }

    pub fn track_dot_subset(&self, idxs: &[usize], q_vec: &[f32]) -> Vec<f32> {
        if q_vec.len() != self.dim {
            return vec![0.0; idxs.len()];
        }
        let max_len = self.track_ids.len();
        let mut valid_pos = Vec::with_capacity(idxs.len());
        let mut valid_idxs = Vec::with_capacity(idxs.len());
        for (pos, &idx) in idxs.iter().enumerate() {
            if idx < max_len {
                valid_pos.push(pos);
                valid_idxs.push(idx);
            }
        }
        if valid_idxs.len() == idxs.len() {
            return self.track_emb.dot_subset(idxs, q_vec);
        }
        let mut out = vec![0.0; idxs.len()];
        if !valid_idxs.is_empty() {
            let dots = self.track_emb.dot_subset(&valid_idxs, q_vec);
            for (pos, score) in valid_pos.into_iter().zip(dots) {
                out[pos] = score;
            }
        }
        out
    }

    /// Resolve a track identifier (MBID, alias, or ISRC) directly to `(canonical_mbid, row_index)`.
    pub fn resolve_track_index(&self, value: &str) -> Option<(String, usize)> {
        let id = self.resolve_track_id(value)?;
        let idx = self.track_ids.get_index(&id)?;
        Some((id, idx))
    }

    /// Resolve an album identifier (Release Group MBID, alias, or UPC/barcode) to `(canonical_mbid, row_index)`.
    pub fn resolve_album_index(&self, value: &str) -> Option<(String, usize)> {
        let id = self.resolve_album_id(value)?;
        let idx = self.album_ids.get_index(&id)?;
        Some((id, idx))
    }

    /// Resolve an artist identifier (MBID, alias, name, or track ID) to `(canonical_mbid, row_index)`.
    pub fn resolve_artist_index(&self, value: &str) -> Option<(String, usize)> {
        let id = self.resolve_artist_id(value)?;
        let idx = self.artist_ids.get_index(&id)?;
        Some((id, idx))
    }

    /// Resolve a genre name (case-insensitive) to its `genre_emb` row index.
    pub fn resolve_genre_index(&self, name: &str) -> Option<usize> {
        self.genre_to_idx.get(&name.trim().to_lowercase()).copied()
    }

    /// True if two artist MBIDs are the same artist or known self-aliases in `artist_graph.json`.
    pub fn is_self_alias(&self, a_mbid: &str, b_mbid: &str) -> bool {
        self.artist_graph.is_self_alias(a_mbid, b_mbid)
    }

    /// True if two artist MBIDs are self-aliases or related side projects in `artist_graph.json`.
    pub fn is_same_artist_family(&self, a_mbid: &str, b_mbid: &str) -> bool {
        self.artist_graph.same_family(a_mbid, b_mbid)
    }

    /// Look up the MusicBrainz work ID for a recording in the bundle (for cover/version dedup).
    pub fn track_work_id(&self, recording_mbid: &str) -> Option<String> {
        self.metadata
            .get_track(recording_mbid)
            .and_then(|m| m.work_id.clone())
    }

    /// Drop idle ONNX sessions (for `OnnxLifecycle::IdleUnload`) and trim OS allocator arenas.
    pub fn evict_idle_onnx(&self) {
        if let Some(v) = &self.vibe {
            v.evict_idle();
        }
        if let Some(a) = &self.acarec {
            a.evict_idle();
        }
    }

    /// Resolve positive/negative seeds once into a reusable `ResolvedQuery` for low-level row scoring.
    pub fn resolve_query(
        &self,
        seeds: &[SeedSpec],
        cold_recordings: &[ColdRecordingSeed],
    ) -> Option<ResolvedQuery> {
        let (q_opt, pos, neg, resolved_seeds, unresolved_seeds) =
            self.resolve_all_seeds(seeds, cold_recordings);
        let query_vector = q_opt?;
        Some(ResolvedQuery {
            query_vector,
            resolved_seeds,
            unresolved_seeds,
            pos,
            neg,
        })
    }

    /// Resolve a stateless [`TasteProfile`] (and optional negative seeds) into a reusable
    /// seedless `ResolvedQuery` for low-level row scoring via [`Self::score_table_rows`].
    pub fn resolve_profile_query(
        &self,
        profile: &TasteProfile,
        neg_seeds: &[SeedSpec],
    ) -> Result<Option<ResolvedQuery>> {
        let (q_opt, pos, neg, resolved_seeds, unresolved_seeds, _, _) =
            self.resolve_seeds_or_profile(neg_seeds, &[], Some(profile))?;
        let Some(query_vector) = q_opt else {
            return Ok(None);
        };
        Ok(Some(ResolvedQuery {
            query_vector,
            resolved_seeds,
            unresolved_seeds,
            pos,
            neg,
        }))
    }

    /// Score arbitrary pre-resolved row indices in a single embedding table against a `ResolvedQuery`,
    /// returning exact scores along with the query-specific mean and standard deviation over a fixed
    /// 512-row background sample of the same table (for cross-table z-score calibration).
    pub fn score_table_rows(
        &self,
        table: EntityTable,
        row_idxs: &[usize],
        query: &ResolvedQuery,
        opts: &RerankOptions,
    ) -> TableRowScores {
        if query.query_vector.len() != self.dim {
            return TableRowScores {
                scores: vec![0.0; row_idxs.len()],
                bg_mean: 0.0,
                bg_std: 1.0,
            };
        }
        let (mat, bg_idxs, table_len) = match table {
            EntityTable::Recording => (
                &self.track_emb,
                self.bg_track_idxs.as_slice(),
                self.track_ids.len(),
            ),
            EntityTable::ReleaseGroup => (
                &self.album_emb,
                self.bg_album_idxs.as_slice(),
                self.album_ids.len(),
            ),
            EntityTable::Artist => (
                &self.artist_emb,
                self.bg_artist_idxs.as_slice(),
                self.artist_ids.len(),
            ),
            EntityTable::Genre => (
                &self.genre_emb,
                self.bg_genre_idxs.as_slice(),
                self.genre_ids.len(),
            ),
        };
        if row_idxs.iter().all(|&i| i < table_len) {
            return self.score_rows_with_bg(
                mat,
                bg_idxs,
                row_idxs,
                &query.query_vector,
                &query.pos,
                &query.neg,
                opts,
            );
        }
        let mut valid_pos = Vec::with_capacity(row_idxs.len());
        let mut valid_idxs = Vec::with_capacity(row_idxs.len());
        for (pos, &idx) in row_idxs.iter().enumerate() {
            if idx < table_len {
                valid_pos.push(pos);
                valid_idxs.push(idx);
            }
        }
        let mut scores = vec![f32::NEG_INFINITY; row_idxs.len()];
        let valid = self.score_rows_with_bg(
            mat,
            bg_idxs,
            &valid_idxs,
            &query.query_vector,
            &query.pos,
            &query.neg,
            opts,
        );
        for (pos, s) in valid_pos.into_iter().zip(valid.scores) {
            scores[pos] = s;
        }
        TableRowScores {
            scores,
            bg_mean: valid.bg_mean,
            bg_std: valid.bg_std,
        }
    }

    pub fn predict_cold_recording(
        &self,
        seed: &ColdRecordingSeed,
    ) -> Result<Option<(Vec<f32>, String)>> {
        let artist_id = self.resolve_artist_id_from_cold_seed(seed);
        let Some(aid) = artist_id else {
            return Ok(None);
        };

        if let Some(acarec) = &self.acarec
            && let Some(top_tids) = self.metadata.get_artist_top_tracks(&aid)
        {
            let kept: Vec<(String, usize)> = top_tids
                .into_iter()
                .filter_map(|t| self.track_ids.get_index(&t).map(|idx| (t, idx)))
                .take(acarec.max_ctx)
                .collect();
            if !kept.is_empty() {
                let mut metas = Vec::with_capacity(kept.len());
                let mut ctx_embs = Vec::with_capacity(kept.len());
                for (tid, idx) in &kept {
                    metas.push(self.metadata.get_track(tid));
                    ctx_embs.push(self.track_emb.get_row(*idx));
                }
                let empty_genres: Vec<String> = Vec::new();
                let ctx_recs: Vec<ContentRecord<'_>> = metas
                    .iter()
                    .map(|tm| ContentRecord {
                        title: tm.as_ref().map(|m| m.title.as_str()).unwrap_or(""),
                        genres: tm
                            .as_ref()
                            .map(|m| m.genres.as_slice())
                            .unwrap_or(&empty_genres),
                        duration_ms: None,
                        explicit: false,
                        release_year: None,
                    })
                    .collect();
                let target = ContentRecord {
                    title: seed.title.as_deref().unwrap_or(""),
                    genres: &seed.genres,
                    duration_ms: seed.duration_ms,
                    explicit: seed.explicit.unwrap_or(false),
                    release_year: seed.release_year,
                };
                match acarec.predict(&target, &ctx_recs, &ctx_embs) {
                    Ok(vec) => return Ok(Some((vec, "artist_catalog_attention".to_string()))),
                    Err(e) => tracing::warn!("ACARec predict failed: {e}"),
                }
            }
        }

        if let Some(aidx) = self.artist_ids.get_index(&aid) {
            return Ok(Some((self.artist_emb.get_row(aidx), "artist".to_string())));
        }
        Ok(None)
    }

    fn resolve_artist_id_from_cold_seed(&self, seed: &ColdRecordingSeed) -> Option<String> {
        if let Some(ref aid) = seed.artist_mbid
            && let Some(canon) = self.resolve_artist_id(aid)
        {
            return Some(canon);
        }
        if let Some(ref name) = seed.artist_name {
            return self.resolve_artist_by_name(name);
        }
        None
    }

    pub fn resolve_track_id(&self, value: &str) -> Option<String> {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            return None;
        }
        if self.track_ids.contains(trimmed) {
            return Some(trimmed.to_string());
        }
        if let Some(c) = self.metadata.resolve_alias("track", trimmed)
            && self.track_ids.contains(&c)
        {
            return Some(c);
        }
        let isrc = norm_isrc(trimmed);
        if isrc != trimmed
            && let Some(c) = self.metadata.resolve_alias("track", &isrc)
            && self.track_ids.contains(&c)
        {
            return Some(c);
        }
        None
    }

    pub fn resolve_album_id(&self, value: &str) -> Option<String> {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            return None;
        }
        if self.album_ids.contains(trimmed) {
            return Some(trimmed.to_string());
        }
        if let Some(c) = self.metadata.resolve_alias("album", trimmed)
            && self.album_ids.contains(&c)
        {
            return Some(c);
        }
        // Normalized UPC/barcode lookup (digits-only, plus stripped leading zeros)
        let digits: String = trimmed.chars().filter(|c| c.is_ascii_digit()).collect();
        if digits.len() >= 8 {
            if digits != trimmed
                && let Some(c) = self.metadata.resolve_alias("album", &digits)
                && self.album_ids.contains(&c)
            {
                return Some(c);
            }
            let no_lead = digits.trim_start_matches('0');
            if !no_lead.is_empty()
                && no_lead != digits
                && let Some(c) = self.metadata.resolve_alias("album", no_lead)
                && self.album_ids.contains(&c)
            {
                return Some(c);
            }
        }
        None
    }

    pub fn resolve_artist_by_name(&self, name: &str) -> Option<String> {
        let low = name.trim().to_lowercase();
        if low.is_empty() {
            return None;
        }
        if let Some(aid) = self.metadata.resolve_artist_name(&low)
            && self.artist_ids.contains(&aid)
        {
            return Some(aid);
        }
        let folded = fold_ascii(&low);
        if folded != low
            && !folded.is_empty()
            && let Some(aid) = self.metadata.resolve_artist_name(&folded)
            && self.artist_ids.contains(&aid)
        {
            return Some(aid);
        }
        None
    }

    pub fn resolve_artist_id(&self, value: &str) -> Option<String> {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            return None;
        }
        if self.artist_ids.contains(trimmed) {
            return Some(trimmed.to_string());
        }
        if let Some(c) = self.metadata.resolve_alias("artist", trimmed)
            && self.artist_ids.contains(&c)
        {
            return Some(c);
        }
        if let Some(aid) = self.resolve_artist_by_name(trimmed) {
            return Some(aid);
        }
        // Fallback: if caller passed a track ID/ISRC, resolve its primary artist
        if let Some(tid) = self.resolve_track_id(trimmed)
            && let Some(tm) = self.metadata.get_track(&tid)
        {
            for aid in &tm.artist_ids {
                if self.artist_ids.contains(aid) {
                    return Some(aid.clone());
                }
            }
        }
        None
    }

    pub fn resolve_batch(&self, queries: &[ResolveQuery]) -> ResolveResponse {
        let mut results = Vec::with_capacity(queries.len());
        for q in queries {
            let st = q.seed_type.trim().to_lowercase();
            let (canon, basis) = match st.as_str() {
                "recording" => match self.resolve_track_id(&q.value) {
                    Some(id) => (Some(id), Some("recording".to_string())),
                    None => (None, None),
                },
                "release_group" | "release-group" => match self.resolve_album_id(&q.value) {
                    Some(id) => (Some(id), Some("release_group".to_string())),
                    None => (None, None),
                },
                "artist" => match self.resolve_artist_id(&q.value) {
                    Some(id) => (Some(id), Some("artist".to_string())),
                    None => (None, None),
                },
                "genre" => {
                    let g = q.value.trim().to_lowercase();
                    match self.genre_to_idx.get(&g) {
                        Some(&idx) => {
                            (Some(self.genre_ids[idx].clone()), Some("genre".to_string()))
                        }
                        None => (None, None),
                    }
                }
                _ => (None, None),
            };
            results.push(ResolveResultItem {
                seed_type: q.seed_type.clone(),
                value: q.value.clone(),
                resolved: canon.is_some(),
                canonical_mbid: canon,
                basis,
            });
        }
        ResolveResponse {
            model_version: self.model_version.clone(),
            results,
        }
    }

    fn resolve_seed(&self, seed: &SeedSpec) -> Option<ResolvedSeed> {
        let val = seed.value.trim();
        if val.is_empty() {
            return None;
        }
        match seed.entity_type {
            SeedType::Recording => {
                let tid = self.resolve_track_id(val)?;
                let idx = self.track_ids.get_index(&tid)?;
                Some(ResolvedSeed {
                    vector: self.track_emb.get_row(idx),
                    weight: seed.weight,
                    basis: "recording".to_string(),
                    exclude_track_id: Some(tid.clone()),
                    resolved_entity_id: Some(tid),
                    seed_type: SeedType::Recording,
                    raw_value: val.to_string(),
                })
            }
            SeedType::ReleaseGroup => {
                let aid = self.resolve_album_id(val)?;
                let idx = self.album_ids.get_index(&aid)?;
                Some(ResolvedSeed {
                    vector: self.album_emb.get_row(idx),
                    weight: seed.weight,
                    basis: "release_group".to_string(),
                    exclude_track_id: None,
                    resolved_entity_id: Some(aid),
                    seed_type: SeedType::ReleaseGroup,
                    raw_value: val.to_string(),
                })
            }
            SeedType::Artist => {
                let aid = self.resolve_artist_id(val)?;
                let idx = self.artist_ids.get_index(&aid)?;
                Some(ResolvedSeed {
                    vector: self.artist_emb.get_row(idx),
                    weight: seed.weight,
                    basis: "artist".to_string(),
                    exclude_track_id: None,
                    resolved_entity_id: Some(aid),
                    seed_type: SeedType::Artist,
                    raw_value: val.to_string(),
                })
            }
            SeedType::Genre => {
                let idx = *self.genre_to_idx.get(&val.to_lowercase())?;
                Some(ResolvedSeed {
                    vector: self.genre_emb.get_row(idx),
                    weight: seed.weight,
                    basis: "genre".to_string(),
                    exclude_track_id: None,
                    resolved_entity_id: Some(self.genre_ids[idx].clone()),
                    seed_type: SeedType::Genre,
                    raw_value: val.to_string(),
                })
            }
            SeedType::Mood => {
                let vibe = self.vibe.as_ref()?;
                let vec = vibe.encode(val).ok()?;
                Some(ResolvedSeed {
                    vector: vec,
                    weight: seed.weight,
                    basis: "mood".to_string(),
                    exclude_track_id: None,
                    resolved_entity_id: None,
                    seed_type: SeedType::Mood,
                    raw_value: val.to_string(),
                })
            }
            SeedType::ColdRecording | SeedType::ProfileCenter => None,
        }
    }

    /// Build a stateless multi-interest `TasteProfile` (centers of gravity) from a user's
    /// library items (release groups, loved recordings, and/or followed artists).
    pub fn build_profile(
        &self,
        items: &[SeedSpec],
        opts: &BuildProfileOptions,
    ) -> Result<BuildProfileResponse> {
        let mut seen: HashSet<(SeedType, String)> = HashSet::new();
        let mut artist_counts: HashMap<String, usize> = HashMap::new();
        let mut vecs: Vec<Vec<f32>> = Vec::new();
        let mut weights: Vec<f32> = Vec::new();
        let mut unresolved_items: Vec<UnresolvedSeed> = Vec::new();

        for item in items {
            let trimmed = item.value.trim();
            if trimmed.is_empty() || item.weight <= 0.0 || !item.weight.is_finite() {
                continue;
            }
            if let Some(rs) = self.resolve_seed(item) {
                let dedup_key = (
                    rs.seed_type,
                    rs.resolved_entity_id
                        .clone()
                        .unwrap_or_else(|| trimmed.to_lowercase()),
                );
                if seen.insert(dedup_key) {
                    // Sub-linear per-artist damping (1/sqrt(m)) prevents one prolific artist's
                    // discography from monopolizing the user's taste centers.
                    let primary_artist = match (rs.seed_type, rs.resolved_entity_id.as_deref()) {
                        (SeedType::Artist, Some(aid)) => Some(aid.to_string()),
                        (SeedType::ReleaseGroup, Some(rgid)) => self
                            .metadata
                            .get_album(rgid)
                            .and_then(|am| am.artist_ids.first().cloned()),
                        (SeedType::Recording, Some(tid)) => self
                            .metadata
                            .get_track(tid)
                            .and_then(|tm| tm.artist_ids.first().cloned()),
                        _ => None,
                    };
                    let damp = if let Some(aid) = primary_artist {
                        let cnt = artist_counts.entry(aid).or_insert(0);
                        *cnt += 1;
                        1.0 / (*cnt as f32).sqrt()
                    } else {
                        1.0
                    };
                    vecs.push(rs.vector);
                    weights.push(item.weight * damp);
                }
            } else {
                unresolved_items.push(UnresolvedSeed {
                    seed_type: item.entity_type.as_str().to_string(),
                    value: trimmed.to_string(),
                });
            }
        }

        let resolved_count = vecs.len();
        let unresolved_count = unresolved_items.len();
        let raw_clusters =
            spherical_kmeans(&vecs, &weights, opts.k, opts.max_clusters.clamp(1, 16));

        // Auto-label each cluster with its top-3 nearest genres from genre_emb.
        let centers: Vec<ProfileCenter> = if raw_clusters.is_empty() {
            Vec::new()
        } else {
            let genre_idxs: Vec<usize> = (0..self.genre_ids.len()).collect();
            let center_refs: Vec<&[f32]> =
                raw_clusters.iter().map(|c| c.vector.as_slice()).collect();
            let g_dots = if genre_idxs.is_empty() {
                Vec::new()
            } else {
                self.genre_emb.dot_subset_multi(&genre_idxs, &center_refs)
            };
            raw_clusters
                .into_iter()
                .enumerate()
                .map(|(ci, rc)| {
                    let top_genres = if let Some(sims) = g_dots.get(ci) {
                        let mut pairs: Vec<(usize, f32)> =
                            sims.iter().copied().enumerate().collect();
                        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                        pairs
                            .into_iter()
                            .take(3)
                            .map(|(gi, _)| self.genre_ids[gi].clone())
                            .collect()
                    } else {
                        Vec::new()
                    };
                    ProfileCenter {
                        weight: rc.weight,
                        vector: rc.vector,
                        top_genres,
                        item_count: rc.item_count,
                    }
                })
                .collect()
        };

        Ok(BuildProfileResponse {
            profile: TasteProfile {
                model_version: self.model_version.clone(),
                dim: self.dim,
                centers,
                item_count: resolved_count,
            },
            resolved_count,
            unresolved_count,
            unresolved_items,
        })
    }

    #[allow(clippy::type_complexity)]
    fn validate_profile(
        &self,
        profile: Option<&TasteProfile>,
    ) -> Result<Option<(Vec<Vec<f32>>, Vec<f32>)>> {
        let Some(p) = profile else {
            return Ok(None);
        };
        if p.centers.is_empty() {
            return Ok(None);
        }
        if !p.model_version.is_empty() && p.model_version != self.model_version {
            return Err(RecError::InvalidRequest(format!(
                "Profile model_version '{}' does not match engine model_version '{}'; rebuild profile",
                p.model_version, self.model_version
            )));
        }
        if p.dim != self.dim {
            return Err(RecError::InvalidRequest(format!(
                "Profile dim {} does not match engine dim {} (model {}); rebuild profile",
                p.dim, self.dim, self.model_version
            )));
        }
        if p.centers.len() > 16 {
            return Err(RecError::InvalidRequest(format!(
                "Profile has {} centers (maximum 16)",
                p.centers.len()
            )));
        }
        let mut vecs = Vec::with_capacity(p.centers.len());
        let mut ws = Vec::with_capacity(p.centers.len());
        for c in &p.centers {
            if c.vector.len() != self.dim {
                return Err(RecError::InvalidRequest(format!(
                    "Profile center vector length {} does not match engine dim {}",
                    c.vector.len(),
                    self.dim
                )));
            }
            let mut v = c.vector.clone();
            l2_normalize_inplace(&mut v);
            vecs.push(v);
            ws.push(if c.weight.is_finite() && c.weight > 0.0 {
                c.weight
            } else {
                1.0
            });
        }
        let w_sum: f32 = ws.iter().sum::<f32>().max(1e-8);
        for w in &mut ws {
            *w /= w_sum;
        }
        Ok(Some((vecs, ws)))
    }

    #[allow(clippy::type_complexity)]
    fn resolve_seeds_or_profile(
        &self,
        seeds: &[SeedSpec],
        cold_recordings: &[ColdRecordingSeed],
        profile: Option<&TasteProfile>,
    ) -> Result<(
        Option<Vec<f32>>,
        Vec<ResolvedSeed>,
        Vec<ResolvedSeed>,
        Vec<ResolvedSeedInfo>,
        Vec<UnresolvedSeed>,
        Option<(Vec<Vec<f32>>, Vec<f32>)>,
        bool,
    )> {
        let prepared_profile = self.validate_profile(profile)?;
        let has_input_pos_seeds =
            seeds.iter().any(|s| s.weight > 0.0) || cold_recordings.iter().any(|c| c.weight > 0.0);
        let (mut query_opt, mut pos, neg, resolved_info, unresolved) =
            self.resolve_all_seeds(seeds, cold_recordings);

        // Seedless "For You" mode ONLY when the caller supplied no positive seeds.
        // Never silently fall back to "For You" when caller-provided seeds failed to resolve.
        let mut is_seedless_profile = false;
        let boost_profile = if !has_input_pos_seeds {
            if let Some((p_vecs, p_ws)) = prepared_profile {
                is_seedless_profile = true;
                let mut q = vec![0.0f32; self.dim];
                for (i, (mut v, w)) in p_vecs.into_iter().zip(p_ws).enumerate() {
                    if !neg.is_empty() {
                        apply_orthogonal_negative_projection(&mut v, &neg);
                        l2_normalize_inplace(&mut v);
                    }
                    for (a, &b) in q.iter_mut().zip(v.iter()) {
                        *a += w * b;
                    }
                    pos.push(ResolvedSeed {
                        vector: v,
                        weight: w,
                        basis: "profile".to_string(),
                        exclude_track_id: None,
                        resolved_entity_id: None,
                        seed_type: SeedType::ProfileCenter,
                        raw_value: format!("profile_center_{i}"),
                    });
                }
                l2_normalize_inplace(&mut q);
                query_opt = Some(q);
            }
            None
        } else {
            prepared_profile
        };

        Ok((
            query_opt,
            pos,
            neg,
            resolved_info,
            unresolved,
            boost_profile,
            is_seedless_profile,
        ))
    }

    fn compute_center_bg_means(
        table: &EmbeddingTable,
        bg_idxs: &[usize],
        center_refs: &[&[f32]],
    ) -> Vec<f32> {
        if bg_idxs.is_empty() || center_refs.is_empty() {
            return vec![0.0; center_refs.len()];
        }
        let bg_dots = table.dot_subset_multi(bg_idxs, center_refs);
        let n = bg_idxs.len() as f32;
        bg_dots
            .into_iter()
            .map(|row| row.iter().sum::<f32>() / n)
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn score_profile_and_neg(
        &self,
        table: &EmbeddingTable,
        bg_idxs: &[usize],
        cand_idxs: &[usize],
        pos: &[ResolvedSeed],
        neg: &[ResolvedSeed],
        neg_beta: f32,
        neg_tau: f32,
    ) -> Vec<f32> {
        let n = cand_idxs.len();
        if n == 0 || pos.is_empty() {
            return vec![0.0; n];
        }
        let center_refs: Vec<&[f32]> = pos.iter().map(|p| p.vector.as_slice()).collect();
        let bg_means = Self::compute_center_bg_means(table, bg_idxs, &center_refs);

        let mut all_q: Vec<&[f32]> = Vec::with_capacity(pos.len() + neg.len());
        all_q.extend_from_slice(&center_refs);
        for rs in neg {
            all_q.push(rs.vector.as_slice());
        }
        let dots = table.dot_subset_multi(cand_idxs, &all_q);
        let k = pos.len();
        let ws: Vec<f32> = pos.iter().map(|p| p.weight).collect();
        let mut sims = vec![0.0f32; k];
        let mut out = Vec::with_capacity(n);
        #[allow(clippy::needless_range_loop)]
        for i in 0..n {
            for c in 0..k {
                sims[c] = dots[c][i];
            }
            let mut s = profile_affinity_from_sims(&sims, &ws, Some(&bg_means));
            if !neg.is_empty() {
                s -= compute_negative_penalty(neg, |ni| dots[k + ni][i], neg_beta, neg_tau);
            }
            out.push(s);
        }
        out
    }

    fn apply_profile_boost(
        scores: &mut [f32],
        table: &EmbeddingTable,
        bg_idxs: &[usize],
        cand_idxs: &[usize],
        p_vecs: &[Vec<f32>],
        p_ws: &[f32],
        personalization: f32,
    ) {
        let alpha = personalization.clamp(0.0, 0.6);
        if alpha <= 1e-5 || cand_idxs.is_empty() || p_vecs.is_empty() {
            return;
        }
        let q_refs: Vec<&[f32]> = p_vecs.iter().map(|v| v.as_slice()).collect();
        let bg_means = Self::compute_center_bg_means(table, bg_idxs, &q_refs);
        let dots = table.dot_subset_multi(cand_idxs, &q_refs);
        let k = p_vecs.len();
        let mut sims = vec![0.0f32; k];
        for (i, sc) in scores.iter_mut().enumerate() {
            for c in 0..k {
                sims[c] = dots[c][i];
            }
            let aff = profile_affinity_from_sims(&sims, p_ws, Some(&bg_means));
            // Adaptive gating: out-of-profile exploratory seeds (aff <= 0.15) are not hijacked,
            // while in-profile candidates get convex scale-preserving blending.
            let gate = ((aff - 0.15) / 0.30).clamp(0.0, 1.0);
            let eff = alpha * gate;
            *sc = (1.0 - eff) * *sc + eff * aff;
        }
    }

    #[allow(clippy::type_complexity)]
    fn resolve_all_seeds(
        &self,
        seeds: &[SeedSpec],
        cold_recordings: &[ColdRecordingSeed],
    ) -> (
        Option<Vec<f32>>,
        Vec<ResolvedSeed>,
        Vec<ResolvedSeed>,
        Vec<ResolvedSeedInfo>,
        Vec<UnresolvedSeed>,
    ) {
        let mut pos = Vec::new();
        let mut neg = Vec::new();
        let mut resolved_info = Vec::new();
        let mut unresolved = Vec::new();

        for s in seeds {
            if let Some(rs) = self.resolve_seed(s) {
                resolved_info.push(ResolvedSeedInfo {
                    seed_type: rs.seed_type.as_str().to_string(),
                    value: rs.raw_value.clone(),
                    weight: rs.weight,
                    basis: rs.basis.clone(),
                    resolved_mbid: rs.resolved_entity_id.clone(),
                });
                if rs.weight > 0.0 {
                    pos.push(rs);
                } else if rs.weight < 0.0 {
                    neg.push(rs);
                }
            } else {
                unresolved.push(UnresolvedSeed {
                    seed_type: s.entity_type.as_str().to_string(),
                    value: s.value.clone(),
                });
            }
        }

        for ct in cold_recordings {
            let label = ct
                .title
                .clone()
                .or_else(|| ct.artist_name.clone())
                .or_else(|| ct.artist_mbid.clone())
                .unwrap_or_else(|| "cold_recording".to_string());
            if let Ok(Some((vec, basis))) = self.predict_cold_recording(ct) {
                let aid = self.resolve_artist_id_from_cold_seed(ct);
                let rs = ResolvedSeed {
                    vector: vec,
                    weight: ct.weight,
                    basis: basis.clone(),
                    exclude_track_id: None,
                    resolved_entity_id: aid.clone(),
                    seed_type: SeedType::ColdRecording,
                    raw_value: label.clone(),
                };
                resolved_info.push(ResolvedSeedInfo {
                    seed_type: "cold_recording".to_string(),
                    value: label,
                    weight: ct.weight,
                    basis,
                    resolved_mbid: aid,
                });
                if rs.weight > 0.0 {
                    pos.push(rs);
                } else if rs.weight < 0.0 {
                    neg.push(rs);
                }
            } else {
                unresolved.push(UnresolvedSeed {
                    seed_type: "cold_recording".to_string(),
                    value: label,
                });
            }
        }

        if pos.is_empty() {
            return (None, pos, neg, resolved_info, unresolved);
        }

        let query = self.build_query_vector(&pos, &neg);
        (query, pos, neg, resolved_info, unresolved)
    }

    fn build_query_vector(&self, pos: &[ResolvedSeed], neg: &[ResolvedSeed]) -> Option<Vec<f32>> {
        let mut ent_vec = vec![0.0f32; self.dim];
        let mut mood_vec = vec![0.0f32; self.dim];
        let mut w_ent = 0.0f32;
        let mut w_mood = 0.0f32;

        for r in pos {
            if r.basis == "mood" {
                w_mood += r.weight;
                for (a, &b) in mood_vec.iter_mut().zip(r.vector.iter()) {
                    *a += r.weight * b;
                }
            } else {
                w_ent += r.weight;
                for (a, &b) in ent_vec.iter_mut().zip(r.vector.iter()) {
                    *a += r.weight * b;
                }
            }
        }

        let mut q = if w_ent > 0.0 && w_mood > 0.0 {
            l2_normalize_inplace(&mut ent_vec);
            l2_normalize_inplace(&mut mood_vec);
            let alpha = (0.55 * w_mood / (w_ent + w_mood)).min(0.38);
            ent_vec
                .iter()
                .zip(mood_vec.iter())
                .map(|(&e, &m)| (1.0 - alpha) * e + alpha * m)
                .collect()
        } else if w_ent > 0.0 {
            ent_vec
        } else {
            mood_vec
        };

        if !l2_normalize_inplace(&mut q) {
            return None;
        }

        if !neg.is_empty() {
            apply_orthogonal_negative_projection(&mut q, neg);
            if !l2_normalize_inplace(&mut q) {
                return None;
            }
        }

        Some(q)
    }

    #[allow(clippy::too_many_arguments)]
    fn score_multi_and_neg(
        &self,
        base_scores: &[f32],
        mat: &EmbeddingTable,
        cand_idxs: &[usize],
        pos: &[ResolvedSeed],
        neg: &[ResolvedSeed],
        lse_temp: f32,
        neg_beta: f32,
        neg_tau: f32,
    ) -> Vec<f32> {
        let n = base_scores.len();
        if n == 0 {
            return Vec::new();
        }
        if pos.len() <= 1 && neg.is_empty() {
            return base_scores.to_vec();
        }

        let ent_pos: Vec<&ResolvedSeed> = pos.iter().filter(|r| r.basis != "mood").collect();
        let mood_pos: Vec<&ResolvedSeed> = pos.iter().filter(|r| r.basis == "mood").collect();

        // Build all query vectors once so dot_subset_multi does a single pass over packed embeddings
        // with zero rht_inverse calls on candidates.
        let mut mood_comb: Option<Vec<f32>> = None;
        if !ent_pos.is_empty() && !mood_pos.is_empty() {
            let mut m_vec = vec![0.0f32; self.dim];
            for r in &mood_pos {
                for (a, &b) in m_vec.iter_mut().zip(r.vector.iter()) {
                    *a += r.weight * b;
                }
            }
            l2_normalize_inplace(&mut m_vec);
            mood_comb = Some(m_vec);
        }

        let mut all_q: Vec<&[f32]> = Vec::new();
        let ent_start = 0usize;
        let ent_len = if !ent_pos.is_empty() {
            for r in &ent_pos {
                all_q.push(r.vector.as_slice());
            }
            ent_pos.len()
        } else {
            for r in &mood_pos {
                all_q.push(r.vector.as_slice());
            }
            mood_pos.len()
        };
        let mood_comb_idx = if let Some(ref mv) = mood_comb {
            let idx = all_q.len();
            all_q.push(mv.as_slice());
            Some(idx)
        } else {
            None
        };
        let neg_start = all_q.len();
        for r in neg {
            all_q.push(r.vector.as_slice());
        }

        let all_dots = mat.dot_subset_multi(cand_idxs, &all_q);

        let score_group_from_dots = |group: &[&ResolvedSeed], start: usize| -> Vec<f32> {
            if group.len() == 1 {
                return all_dots[start].clone();
            }
            let total_w: f32 = group.iter().map(|r| r.weight).sum::<f32>().max(1e-8);
            let weights: Vec<f32> = group.iter().map(|r| r.weight / total_w).collect();
            let mut out = Vec::with_capacity(n);
            #[allow(clippy::needless_range_loop)]
            for i in 0..n {
                let mut max_s = f32::NEG_INFINITY;
                for g_i in 0..group.len() {
                    let s = all_dots[start + g_i][i];
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f32;
                for g_i in 0..group.len() {
                    let s = all_dots[start + g_i][i];
                    sum_exp += weights[g_i] * ((s - max_s) * lse_temp).exp();
                }
                out.push(max_s + sum_exp.max(1e-12).ln() / lse_temp);
            }
            out
        };

        let mut scores = if let Some(m_idx) = mood_comb_idx {
            let ent_scores = score_group_from_dots(&ent_pos, ent_start);
            let mood_scores = &all_dots[m_idx];
            let w_e: f32 = ent_pos.iter().map(|r| r.weight).sum();
            let w_m: f32 = mood_pos.iter().map(|r| r.weight).sum();
            let alpha = (0.48 * w_m / (w_e + w_m)).min(0.34);

            let mean_e = ent_scores.iter().sum::<f32>() / n as f32;
            let std_e = (ent_scores
                .iter()
                .map(|&s| (s - mean_e).powi(2))
                .sum::<f32>()
                / n as f32)
                .sqrt()
                .max(1e-4);
            let mean_m = mood_scores.iter().sum::<f32>() / n as f32;
            let std_m = (mood_scores
                .iter()
                .map(|&s| (s - mean_m).powi(2))
                .sum::<f32>()
                / n as f32)
                .sqrt()
                .max(1e-4);

            ent_scores
                .iter()
                .zip(mood_scores.iter())
                .map(|(&es, &ms)| {
                    let ms_adj = mean_e + (ms - mean_m) * (std_e / std_m);
                    (1.0 - alpha) * es + alpha * ms_adj
                })
                .collect()
        } else if !ent_pos.is_empty() {
            score_group_from_dots(&ent_pos, ent_start)
        } else {
            let _ = ent_len;
            score_group_from_dots(&mood_pos, ent_start)
        };

        if !neg.is_empty() {
            for (i, sc) in scores.iter_mut().enumerate() {
                let penalty = compute_negative_penalty(
                    neg,
                    |n_i| all_dots[neg_start + n_i][i],
                    neg_beta,
                    neg_tau,
                );
                *sc -= penalty;
            }
        }
        scores
    }

    fn mmr_select_indices(
        scores: &[f32],
        embs: &[Vec<f32>],
        diversity: f32,
        limit: usize,
    ) -> (Vec<usize>, Vec<f32>) {
        let n = scores.len();
        let k = n.min(limit);
        if k == 0 {
            return (Vec::new(), Vec::new());
        }
        let mut selected = Vec::with_capacity(k);
        let mut sel_scores = Vec::with_capacity(k);
        let mut chosen = vec![false; n];
        let mut max_sim = vec![f32::NEG_INFINITY; n];
        let tau = 0.55f32;

        // First pick: highest base score
        let first = (0..n)
            .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .unwrap();
        chosen[first] = true;
        selected.push(first);
        sel_scores.push(scores[first]);

        for _ in 1..k {
            let last = *selected.last().unwrap();
            let last_emb = &embs[last];
            let mut best_i = None;
            let mut best_val = f32::NEG_INFINITY;

            for i in 0..n {
                if chosen[i] {
                    continue;
                }
                let s = dot_f32(&embs[i], last_emb);
                if s > max_sim[i] {
                    max_sim[i] = s;
                }
                let pen = (max_sim[i] - tau).max(0.0);
                let val = scores[i] - diversity * pen;
                if val > best_val {
                    best_val = val;
                    best_i = Some(i);
                }
            }
            let Some(bi) = best_i else { break };
            chosen[bi] = true;
            selected.push(bi);
            sel_scores.push(best_val);
        }
        (selected, sel_scores)
    }

    fn search_ann(
        &self,
        q_vec: &[f32],
        pos: &[ResolvedSeed],
        mat: &EmbeddingTable,
        ann: &BinaryHnswIndex,
        k: usize,
    ) -> Result<(Vec<usize>, Vec<f32>)> {
        let k_eff = k.min(mat.n_rows());
        if k_eff == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let is_profile_multi =
            pos.len() > 1 && pos.iter().all(|p| p.seed_type == SeedType::ProfileCenter);

        if is_profile_multi {
            // Probe ALL profile centers with weight-proportional budgets + floor,
            // skipping the averaged q_vec probe and dead q_vec dot-product sort.
            let mut raw_idxs: Vec<usize> = Vec::new();
            let mut seen: HashSet<usize> = HashSet::new();
            let min_per_center = (k_eff / pos.len()).clamp(120, 450).min(mat.n_rows());
            let total_budget = (k_eff * 2).min(mat.n_rows());
            for rs in pos {
                let per_k = ((total_budget as f32 * rs.weight).round() as usize)
                    .max(min_per_center)
                    .min(mat.n_rows());
                for idx in ann.search_candidates(&rs.vector, per_k)? {
                    if seen.insert(idx) {
                        raw_idxs.push(idx);
                    }
                }
            }
            let n = raw_idxs.len();
            return Ok((raw_idxs, vec![0.0; n]));
        }

        let mut raw_idxs = ann.search_candidates(q_vec, k_eff)?;

        // Multi-probe union for multi-seed queries: probe up to 4 highest-weighted
        // positive seeds individually so distant modes enter the candidate pool for LSE.
        if pos.len() > 1 {
            let mut seen: HashSet<usize> = raw_idxs.iter().copied().collect();
            let mut ranked_pos: Vec<usize> = (0..pos.len()).collect();
            ranked_pos.sort_by(|&a, &b| pos[b].weight.total_cmp(&pos[a].weight));
            let per_probe_k = (k_eff / 3).clamp(150, 600).min(mat.n_rows());
            for &pi in ranked_pos.iter().take(4) {
                for idx in ann.search_candidates(&pos[pi].vector, per_probe_k)? {
                    if seen.insert(idx) {
                        raw_idxs.push(idx);
                    }
                }
            }
            let n = raw_idxs.len();
            return Ok((raw_idxs, vec![0.0; n]));
        }

        let raw_scores = mat.dot_subset(&raw_idxs, q_vec);
        let mut pairs: Vec<(usize, f32)> = raw_idxs.into_iter().zip(raw_scores).collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        pairs.truncate(k_eff);
        let (idxs, scores): (Vec<usize>, Vec<f32>) = pairs.into_iter().unzip();
        Ok((idxs, scores))
    }

    /// Find recordings similar to a single seed recording (MBID or ISRC).
    pub fn similar_recordings(
        &self,
        id: &str,
        opts: &RecordingRecommendOptions,
    ) -> Result<RecordingRecommendationResponse> {
        let seeds = vec![SeedSpec {
            entity_type: SeedType::Recording,
            value: id.to_string(),
            weight: 1.0,
        }];
        self.recommend_recordings(&seeds, &[], opts)
    }

    /// Find release groups (albums) similar to a single seed release group (MBID or UPC).
    pub fn similar_release_groups(
        &self,
        id: &str,
        opts: &ReleaseGroupRecommendOptions,
    ) -> Result<ReleaseGroupRecommendationResponse> {
        let seeds = vec![SeedSpec {
            entity_type: SeedType::ReleaseGroup,
            value: id.to_string(),
            weight: 1.0,
        }];
        self.recommend_release_groups(&seeds, &[], opts)
    }

    /// Find artists similar to a single seed artist (MBID or name).
    pub fn similar_artists(
        &self,
        id: &str,
        opts: &ArtistRecommendOptions,
    ) -> Result<ArtistRecommendationResponse> {
        let seeds = vec![SeedSpec {
            entity_type: SeedType::Artist,
            value: id.to_string(),
            weight: 1.0,
        }];
        self.recommend_artists(&seeds, &[], opts)
    }

    /// Recommend next recordings given a session's recent listens (exponentially
    /// recency-weighted) and skipped recordings (penalized with negative weight).
    pub fn recommend_next(
        &self,
        recent_recordings: &[String],
        skipped_recordings: &[String],
        opts: &RecordingRecommendOptions,
    ) -> Result<RecordingRecommendationResponse> {
        if recent_recordings.is_empty() {
            return Err(RecError::InvalidRequest(
                "recent_recordings cannot be empty".into(),
            ));
        }
        let mut seeds = Vec::with_capacity(recent_recordings.len() + skipped_recordings.len());
        let n_rec = recent_recordings.len();
        for (i, tid) in recent_recordings.iter().enumerate() {
            let recency_w = 0.70f32.powi((n_rec - 1 - i) as i32);
            seeds.push(SeedSpec {
                entity_type: SeedType::Recording,
                value: tid.clone(),
                weight: recency_w,
            });
        }
        for tid in skipped_recordings {
            seeds.push(SeedSpec {
                entity_type: SeedType::Recording,
                value: tid.clone(),
                weight: -3.0,
            });
        }
        self.recommend_recordings(&seeds, &[], opts)
    }

    /// Recommend recordings from multi-entity weighted seeds, cold-start recordings,
    /// and/or a stateless multi-interest [`TasteProfile`].
    pub fn recommend_recordings(
        &self,
        seeds: &[SeedSpec],
        cold_recordings: &[ColdRecordingSeed],
        opts: &RecordingRecommendOptions,
    ) -> Result<RecordingRecommendationResponse> {
        let (query_opt, pos, neg, resolved_info, unresolved, boost_profile, is_seedless_profile) =
            self.resolve_seeds_or_profile(seeds, cold_recordings, opts.profile.as_ref())?;
        let Some(q_vec) = query_opt else {
            return Ok(RecordingRecommendationResponse {
                model_version: self.model_version.clone(),
                basis: "none".to_string(),
                resolved_seeds: resolved_info,
                unresolved_seeds: unresolved,
                recordings: Vec::new(),
            });
        };

        let basis = if is_seedless_profile {
            "profile".to_string()
        } else if pos.len() == 1 && neg.is_empty() {
            pos[0].basis.clone()
        } else {
            "multi".to_string()
        };

        let mut excluded: HashSet<String> = HashSet::new();
        let mut seen_work_ids: HashSet<String> = HashSet::new();
        let mut seen_stems: HashSet<(String, String)> = HashSet::new();
        let mut pos_mood_texts: Vec<String> = Vec::new();
        let mut pos_seed_artist_ids: HashSet<String> = HashSet::new();

        for ex in &opts.exclude_recording_mbids {
            excluded.insert(ex.clone());
            if let Some(canon) = self.resolve_track_id(ex) {
                excluded.insert(canon);
            }
        }
        for rs in pos.iter().chain(neg.iter()) {
            if let Some(ref ex_tid) = rs.exclude_track_id {
                excluded.insert(ex_tid.clone());
                if let Some(tm) = self.metadata.get_track(ex_tid) {
                    if let Some(ref wid) = tm.work_id {
                        seen_work_ids.insert(wid.clone());
                    }
                    let (stem, _) = normalize_title_stem(&tm.title);
                    let prim_a = tm.artist_ids.first().cloned().unwrap_or_default();
                    if !stem.is_empty() {
                        seen_stems.insert((prim_a, stem));
                    }
                }
            }
        }
        for rs in &pos {
            if rs.basis == "mood" {
                pos_mood_texts.push(rs.raw_value.clone());
            }
            if let Some(ref eid) = rs.resolved_entity_id {
                match rs.seed_type {
                    SeedType::Artist | SeedType::ColdRecording => {
                        pos_seed_artist_ids.insert(eid.clone());
                    }
                    SeedType::Recording => {
                        if let Some(tm) = self.metadata.get_track(eid) {
                            for a in &tm.artist_ids {
                                pos_seed_artist_ids.insert(a.clone());
                            }
                        }
                    }
                    SeedType::ReleaseGroup => {
                        if let Some(am) = self.metadata.get_album(eid) {
                            for a in &am.artist_ids {
                                pos_seed_artist_ids.insert(a.clone());
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let vibe_dec_range = parse_mood_decade_range(&pos_mood_texts);
        let suppress_worship = !pos_mood_texts.is_empty()
            && !is_religious_mood(&pos_mood_texts)
            && !pos_seed_artist_ids.iter().any(|aid| {
                self.metadata
                    .get_artist(aid)
                    .is_some_and(|am| has_worship_genres(&am.genres))
            });

        let mut pool_k = self
            .track_ids
            .len()
            .min((opts.limit * 15).max(500) + opts.exclude_recording_mbids.len().min(1500));
        if vibe_dec_range.is_some() || suppress_worship {
            pool_k = self.track_ids.len().min(pool_k.max(5000));
        }

        let (cand_idxs, base_scores) =
            self.search_ann(&q_vec, &pos, &self.track_emb, &self.track_ann, pool_k)?;
        if cand_idxs.is_empty() {
            return Ok(RecordingRecommendationResponse {
                model_version: self.model_version.clone(),
                basis,
                resolved_seeds: resolved_info,
                unresolved_seeds: unresolved,
                recordings: Vec::new(),
            });
        }

        let mut scores = if is_seedless_profile {
            self.score_profile_and_neg(
                &self.track_emb,
                &self.bg_track_idxs,
                &cand_idxs,
                &pos,
                &neg,
                opts.neg_beta,
                opts.neg_tau,
            )
        } else if pos.len() > 1 || !neg.is_empty() {
            self.score_multi_and_neg(
                &base_scores,
                &self.track_emb,
                &cand_idxs,
                &pos,
                &neg,
                opts.lse_temp,
                opts.neg_beta,
                opts.neg_tau,
            )
        } else {
            base_scores
        };
        if let Some((ref p_vecs, ref p_ws)) = boost_profile {
            Self::apply_profile_boost(
                &mut scores,
                &self.track_emb,
                &self.bg_track_idxs,
                &cand_idxs,
                p_vecs,
                p_ws,
                opts.personalization,
            );
        }

        // Track-level adjustments: acclaim, live-variant penalty, decade alignment, novelty
        for (j, &t_idx) in cand_idxs.iter().enumerate() {
            let tid = self.track_ids.get_id(t_idx);
            if let Some(tm) = self.metadata.get_track(&tid) {
                if tm.acclaim != 0.0 {
                    scores[j] += 0.025 * tm.acclaim;
                }
                if is_live_variant(&tm.title) {
                    scores[j] -= 0.045;
                }
                if let Some((dec_lo, dec_hi)) = vibe_dec_range
                    && let Some(ref alb_id) = tm.album_id
                    && let Some(am) = self.metadata.get_album(alb_id)
                    && let Some(yr) = am.release_year
                {
                    if yr >= dec_lo && yr <= dec_hi {
                        scores[j] += 0.050;
                    } else if (yr < dec_lo - 4) || (yr > dec_hi + 4) {
                        scores[j] -= 0.045;
                    }
                }
                if opts.novelty != 0.0 {
                    let pop_norm = ((tm.popularity.max(0) as f32) + 1.0).ln() / 12.0;
                    scores[j] -= opts.novelty * pop_norm;
                }
            }
        }

        // Apply hard per-track filters BEFORE MMR so excluded, non-music, or worship
        // tracks never consume MMR slots or distort pairwise diversity.
        let mut sorted_pos: Vec<usize> = (0..scores.len()).collect();
        sorted_pos.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));

        let filter_cap = (opts.limit * 16).max(500);
        let mut valid_pos: Vec<usize> = Vec::with_capacity(sorted_pos.len().min(filter_cap));
        for pos_i in sorted_pos {
            let t_idx = cand_idxs[pos_i];
            let tid = self.track_ids.get_id(t_idx);
            if excluded.contains(&tid) {
                continue;
            }
            let Some(tm) = self.metadata.get_track(&tid) else {
                continue;
            };
            if is_non_music_title(&tm.title)
                || tm
                    .artist_names
                    .first()
                    .is_some_and(|n| is_placeholder_name(n))
            {
                continue;
            }
            if suppress_worship && has_worship_genres(&tm.genres) {
                continue;
            }
            valid_pos.push(pos_i);
            if valid_pos.len() >= filter_cap {
                break;
            }
        }

        let (order, eff_score_map): (Vec<usize>, HashMap<usize, f32>) =
            if opts.diversity > 0.0 && !valid_pos.is_empty() {
                let mmr_limit = valid_pos.len().min((opts.limit * 8).max(250));
                let sub_idxs: Vec<usize> = valid_pos.iter().map(|&p| cand_idxs[p]).collect();
                let sub_scores: Vec<f32> = valid_pos.iter().map(|&p| scores[p]).collect();
                let sub_embs = self.track_emb.get_rows(&sub_idxs);
                let (sub_ord, sub_sc) =
                    Self::mmr_select_indices(&sub_scores, &sub_embs, opts.diversity, mmr_limit);
                let order_list: Vec<usize> = sub_ord.into_iter().map(|i| valid_pos[i]).collect();
                let map: HashMap<usize, f32> = order_list.iter().copied().zip(sub_sc).collect();
                let mut combined = order_list;
                for &p in &valid_pos {
                    if !map.contains_key(&p) {
                        combined.push(p);
                    }
                }
                (combined, map)
            } else {
                (valid_pos, HashMap::new())
            };

        let mut artist_counts: HashMap<String, usize> = HashMap::new();
        let mut album_counts: HashMap<String, usize> = HashMap::new();
        let mut recent_artists: VecDeque<HashSet<String>> = VecDeque::new();
        let mut accepted_prim_aids: Vec<String> = Vec::new();
        let mut related_project_slots = 0usize;
        let mut selected: Vec<RecordingItem> = Vec::with_capacity(opts.limit);

        for pos_i in order {
            if selected.len() >= opts.limit {
                break;
            }
            let t_idx = cand_idxs[pos_i];
            let tid = self.track_ids.get_id(t_idx);
            let Some(tm) = self.metadata.get_track(&tid) else {
                continue;
            };
            if let Some(ref wid) = tm.work_id
                && seen_work_ids.contains(wid)
            {
                continue;
            }
            let (stem, _) = normalize_title_stem(&tm.title);
            let prim_aid = tm.artist_ids.first().cloned().unwrap_or_default();
            if !stem.is_empty() && seen_stems.contains(&(prim_aid.clone(), stem.clone())) {
                continue;
            }
            if opts.max_per_artist > 0
                && !prim_aid.is_empty()
                && artist_counts.get(&prim_aid).copied().unwrap_or(0) >= opts.max_per_artist
            {
                continue;
            }
            if opts.artist_spacing > 0
                && !prim_aid.is_empty()
                && recent_artists.iter().any(|s| s.contains(&prim_aid))
            {
                continue;
            }
            if opts.max_per_release_group > 0
                && let Some(ref alb_id) = tm.album_id
                && album_counts.get(alb_id).copied().unwrap_or(0) >= opts.max_per_release_group
            {
                continue;
            }
            if !prim_aid.is_empty() {
                let mut is_self_dup = false;
                let mut is_rel = false;
                for prev in &accepted_prim_aids {
                    if prev != &prim_aid {
                        if self.artist_graph.is_self_alias(prev, &prim_aid) {
                            is_self_dup = true;
                            break;
                        }
                        if self.artist_graph.is_related_project(prev, &prim_aid) {
                            is_rel = true;
                        }
                    }
                }
                if is_self_dup || (is_rel && related_project_slots >= 1) {
                    continue;
                }
                if is_rel {
                    related_project_slots += 1;
                }
            }

            if let Some(ref wid) = tm.work_id {
                seen_work_ids.insert(wid.clone());
            }
            if !stem.is_empty() {
                seen_stems.insert((prim_aid.clone(), stem));
            }
            if !prim_aid.is_empty() {
                *artist_counts.entry(prim_aid.clone()).or_insert(0) += 1;
                accepted_prim_aids.push(prim_aid.clone());
                if opts.artist_spacing > 0 {
                    let mut set = HashSet::new();
                    for a in &tm.artist_ids {
                        set.insert(a.clone());
                    }
                    recent_artists.push_back(set);
                    while recent_artists.len() > opts.artist_spacing {
                        recent_artists.pop_front();
                    }
                }
            }
            if let Some(ref alb_id) = tm.album_id {
                *album_counts.entry(alb_id.clone()).or_insert(0) += 1;
            }

            let artists: Vec<ArtistRef> = tm
                .artist_ids
                .iter()
                .enumerate()
                .map(|(i, aid)| ArtistRef {
                    artist_mbid: aid.clone(),
                    name: tm
                        .artist_names
                        .get(i)
                        .cloned()
                        .unwrap_or_else(|| aid.clone()),
                })
                .collect();
            let raw_score = eff_score_map.get(&pos_i).copied().unwrap_or(scores[pos_i]);
            let score = (raw_score * 100_000.0).round() / 100_000.0;

            selected.push(RecordingItem {
                recording_mbid: tm.track_id.clone(),
                isrc: tm.isrc.clone(),
                work_mbid: tm.work_id.clone(),
                title: tm.title.clone(),
                artists,
                release_group_mbid: tm.album_id.clone(),
                release_group_title: tm.album_title.clone(),
                genres: tm.genres.clone(),
                score,
            });
        }

        Ok(RecordingRecommendationResponse {
            model_version: self.model_version.clone(),
            basis,
            resolved_seeds: resolved_info,
            unresolved_seeds: unresolved,
            recordings: selected,
        })
    }

    /// Recommend release groups (albums) from multi-entity weighted seeds, cold-start
    /// recordings, and/or a stateless multi-interest [`TasteProfile`].
    pub fn recommend_release_groups(
        &self,
        seeds: &[SeedSpec],
        cold_recordings: &[ColdRecordingSeed],
        opts: &ReleaseGroupRecommendOptions,
    ) -> Result<ReleaseGroupRecommendationResponse> {
        if let (Some(lo), Some(hi)) = (opts.release_year_min, opts.release_year_max)
            && lo > hi
        {
            return Err(RecError::InvalidRequest(
                "release_year_min must be <= release_year_max".into(),
            ));
        }
        let (query_opt, pos, neg, resolved_info, unresolved, boost_profile, is_seedless_profile) =
            self.resolve_seeds_or_profile(seeds, cold_recordings, opts.profile.as_ref())?;
        let Some(query) = query_opt else {
            return Ok(ReleaseGroupRecommendationResponse {
                model_version: self.model_version.clone(),
                resolved_seeds: resolved_info,
                unresolved_seeds: unresolved,
                release_groups: Vec::new(),
            });
        };

        let allowed_types: Option<HashSet<String>> = opts
            .primary_types
            .as_ref()
            .map(|v| v.iter().map(|s| s.to_lowercase()).collect());
        let studio_lp_mode = allowed_types
            .as_ref()
            .is_some_and(|s| s.len() == 1 && s.contains("album"))
            && opts.deduplicate_editions;

        let mut excluded: HashSet<String> = HashSet::new();
        let mut seed_artist_ids: HashSet<String> = HashSet::new();
        let mut seed_followers: Vec<i64> = Vec::new();
        let mut seed_alb_pops: Vec<i64> = Vec::new();
        let mut seed_musicology: HashMap<String, f64> = HashMap::new();
        let mut pos_mood_texts: Vec<String> = Vec::new();

        for ex in &opts.exclude_release_group_mbids {
            excluded.insert(ex.clone());
            if let Some(c) = self.resolve_album_id(ex) {
                excluded.insert(c);
            }
        }
        for rs in pos.iter().chain(neg.iter()) {
            let is_pos = rs.weight > 0.0;
            if rs.basis == "mood" && is_pos {
                pos_mood_texts.push(rs.raw_value.clone());
            }
            if let Some(ref rid) = rs.resolved_entity_id {
                match rs.seed_type {
                    SeedType::ReleaseGroup => {
                        excluded.insert(rid.clone());
                        if let Some(am) = self.metadata.get_album(rid) {
                            if let Some(ref c) = am.canonical_album_id {
                                excluded.insert(c.clone());
                            }
                            if is_pos {
                                if let Some(p) = am.popularity {
                                    seed_alb_pops.push(p);
                                }
                                if let Some(ref mus) = am.musicology {
                                    for (k, &v) in mus {
                                        *seed_musicology.entry(k.clone()).or_insert(0.0) += v;
                                    }
                                }
                            }
                            for (i, aid) in am.artist_ids.iter().enumerate() {
                                seed_artist_ids.insert(aid.clone());
                                if is_pos
                                    && i == 0
                                    && let Some(artm) = self.metadata.get_artist(aid)
                                    && let Some(f) = artm.followers_total
                                {
                                    seed_followers.push(f);
                                }
                            }
                        }
                    }
                    SeedType::Artist | SeedType::ColdRecording => {
                        seed_artist_ids.insert(rid.clone());
                        if is_pos && let Some(artm) = self.metadata.get_artist(rid) {
                            if let Some(f) = artm.followers_total {
                                seed_followers.push(f);
                            }
                            if let Some(ref mus) = artm.musicology {
                                for (k, &v) in mus {
                                    *seed_musicology.entry(k.clone()).or_insert(0.0) += v;
                                }
                            }
                        }
                    }
                    SeedType::Recording => {
                        if let Some(tm) = self.metadata.get_track(rid)
                            && let Some(aid) = tm.artist_ids.first()
                        {
                            seed_artist_ids.insert(aid.clone());
                            if is_pos
                                && let Some(artm) = self.metadata.get_artist(aid)
                                && let Some(f) = artm.followers_total
                            {
                                seed_followers.push(f);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let vibe_dec_range = parse_mood_decade_range(&pos_mood_texts);
        let suppress_worship = !pos_mood_texts.is_empty()
            && !is_religious_mood(&pos_mood_texts)
            && !seed_artist_ids.iter().any(|aid| {
                self.metadata
                    .get_artist(aid)
                    .is_some_and(|am| has_worship_genres(&am.genres))
            });

        let mut eff_min_fol = 0i64;
        let mut eff_min_pop = 0i64;
        if opts.peer_scale {
            if let Some(&min_f) = seed_followers.iter().min() {
                if min_f >= 50_000 {
                    eff_min_fol = ((min_f as f64 * 0.008) as i64).clamp(5_000, 75_000);
                } else {
                    eff_min_fol = 250;
                }
            } else {
                eff_min_fol = 250;
            }
            if let Some(&min_p) = seed_alb_pops.iter().min()
                && min_p >= 35
            {
                eff_min_pop = ((min_p as f64 * 0.38) as i64).clamp(16, 28);
            }
        }

        let has_year_filter = opts.release_year_min.is_some() || opts.release_year_max.is_some();
        let lp_k = self.album_lp_ids.len().min(
            (opts.limit * 45).max(if has_year_filter || vibe_dec_range.is_some() {
                3000
            } else {
                900
            }) + opts.exclude_release_group_mbids.len().min(1500),
        );
        let (idxs, base_scores): (Vec<usize>, Vec<f32>) = if is_seedless_profile && pos.len() > 1 {
            // Probe ALL profile centers proportionally, skipping averaged q_vec and dead sort.
            let mut raw_lp_keys: Vec<usize> = Vec::new();
            let mut seen: HashSet<usize> = HashSet::new();
            let min_per_center = (lp_k / pos.len())
                .clamp(150, 500)
                .min(self.album_lp_ids.len());
            let total_budget = (lp_k * 2).min(self.album_lp_ids.len());
            for rs in &pos {
                let per_k = ((total_budget as f32 * rs.weight).round() as usize)
                    .max(min_per_center)
                    .min(self.album_lp_ids.len());
                for key in self.album_lp_ann.search_candidates(&rs.vector, per_k)? {
                    if seen.insert(key) {
                        raw_lp_keys.push(key);
                    }
                }
            }
            let main_idxs: Vec<usize> = raw_lp_keys
                .into_iter()
                .filter_map(|k| self.album_lp_to_main_idx.get(k).copied().flatten())
                .collect();
            let n = main_idxs.len();
            (main_idxs, vec![0.0; n])
        } else {
            let mut raw_lp_keys = self.album_lp_ann.search_candidates(&query, lp_k)?;
            if pos.len() > 1 {
                let mut seen: HashSet<usize> = raw_lp_keys.iter().copied().collect();
                let mut ranked_pos: Vec<usize> = (0..pos.len()).collect();
                ranked_pos.sort_by(|&a, &b| pos[b].weight.total_cmp(&pos[a].weight));
                let per_probe_k = (lp_k / 3).clamp(150, 600).min(self.album_lp_ids.len());
                for &pi in ranked_pos.iter().take(4) {
                    for key in self
                        .album_lp_ann
                        .search_candidates(&pos[pi].vector, per_probe_k)?
                    {
                        if seen.insert(key) {
                            raw_lp_keys.push(key);
                        }
                    }
                }
                let main_idxs: Vec<usize> = raw_lp_keys
                    .into_iter()
                    .filter_map(|k| self.album_lp_to_main_idx.get(k).copied().flatten())
                    .collect();
                let n = main_idxs.len();
                (main_idxs, vec![0.0; n])
            } else {
                let main_idxs: Vec<usize> = raw_lp_keys
                    .into_iter()
                    .filter_map(|k| self.album_lp_to_main_idx.get(k).copied().flatten())
                    .collect();
                let raw_scores = self.album_emb.dot_subset(&main_idxs, &query);
                let mut pairs: Vec<(usize, f32)> = main_idxs.into_iter().zip(raw_scores).collect();
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                pairs.truncate(lp_k);
                pairs.into_iter().unzip()
            }
        };

        if idxs.is_empty() {
            return Ok(ReleaseGroupRecommendationResponse {
                model_version: self.model_version.clone(),
                resolved_seeds: resolved_info,
                unresolved_seeds: unresolved,
                release_groups: Vec::new(),
            });
        }

        let mut scores = if is_seedless_profile {
            self.score_profile_and_neg(
                &self.album_emb,
                &self.bg_album_idxs,
                &idxs,
                &pos,
                &neg,
                0.65,
                0.12,
            )
        } else if pos.len() > 1 || !neg.is_empty() {
            self.score_multi_and_neg(
                &base_scores,
                &self.album_emb,
                &idxs,
                &pos,
                &neg,
                opts.lse_temp,
                0.65,
                0.12,
            )
        } else {
            base_scores
        };
        if let Some((ref p_vecs, ref p_ws)) = boost_profile {
            Self::apply_profile_boost(
                &mut scores,
                &self.album_emb,
                &self.bg_album_idxs,
                &idxs,
                p_vecs,
                p_ws,
                opts.personalization,
            );
        }

        if opts.peer_scale && studio_lp_mode {
            for (j, &raw_idx) in idxs.iter().enumerate() {
                let aid = self.album_ids.get_id(raw_idx);
                if let Some(am) = self.metadata.get_album(&aid) {
                    if let Some(pop) = am.popularity {
                        scores[j] += 0.040 * (pop as f32 / 100.0);
                    }
                    if let Some(acc) = am.acclaim {
                        scores[j] += 0.032 * (acc as f32);
                    }
                    let (_, had_ed) = normalize_title_stem(&am.title);
                    if had_ed {
                        scores[j] -= 0.015;
                    }
                    if !seed_musicology.is_empty() {
                        scores[j] +=
                            0.045 * musicology_overlap(&seed_musicology, am.musicology.as_ref());
                    }
                    if let Some((dec_lo, dec_hi)) = vibe_dec_range
                        && let Some(yr) = am.release_year
                    {
                        if yr >= dec_lo && yr <= dec_hi {
                            scores[j] += 0.055;
                        } else if yr < dec_lo - 4 || yr > dec_hi + 4 {
                            scores[j] -= 0.050;
                        }
                    }
                }
            }
        }

        let collect = |strict: bool| -> Vec<ReleaseGroupItem> {
            let mut pre_pos: Vec<usize> = Vec::new();
            for (pos_j, &raw_idx) in idxs.iter().enumerate() {
                let aid = self.album_ids.get_id(raw_idx);
                if excluded.contains(&aid) {
                    continue;
                }
                let Some(am) = self.metadata.get_album(&aid) else {
                    continue;
                };
                if let Some(ref c) = am.canonical_album_id
                    && excluded.contains(c)
                {
                    continue;
                }
                if let Some(ref allowed) = allowed_types
                    && let Some(ref at) = am.album_type
                    && !allowed.contains(&at.to_lowercase())
                {
                    continue;
                }
                if opts.min_tracks > 0
                    && let Some(tt) = am.total_tracks
                    && tt < opts.min_tracks
                {
                    continue;
                }
                if let Some(yr_min) = opts.release_year_min
                    && am.release_year.is_none_or(|y| y < yr_min)
                {
                    continue;
                }
                if let Some(yr_max) = opts.release_year_max
                    && am.release_year.is_none_or(|y| y > yr_max)
                {
                    continue;
                }
                if opts.exclude_seed_artists
                    && am.artist_ids.iter().any(|a| seed_artist_ids.contains(a))
                {
                    continue;
                }
                if is_placeholder_name(&am.artist) || is_non_music_title(&am.title) {
                    continue;
                }
                if strict {
                    if studio_lp_mode && is_compilation_or_archival(&am.title) {
                        continue;
                    }
                    if suppress_worship
                        && (has_worship_genres(&am.genres) || has_worship_genres(&am.tags))
                    {
                        continue;
                    }
                    if eff_min_pop > 0 && am.popularity.unwrap_or(0) < eff_min_pop {
                        continue;
                    }
                    if eff_min_fol > 0
                        && let Some(prim) = am.artist_ids.first()
                        && let Some(artm) = self.metadata.get_artist(prim)
                        && artm.followers_total.unwrap_or(0) < eff_min_fol
                    {
                        continue;
                    }
                }
                pre_pos.push(pos_j);
            }

            pre_pos.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
            let mmr_pool = pre_pos.len().min((opts.limit * 8).max(160));
            pre_pos.truncate(mmr_pool);

            let ordered_pos: Vec<(usize, f32)> = if opts.diversity > 0.0 && pre_pos.len() > 1 {
                let sub_scores: Vec<f32> = pre_pos.iter().map(|&p| scores[p]).collect();
                let sub_idxs: Vec<usize> = pre_pos.iter().map(|&p| idxs[p]).collect();
                let sub_embs = self.album_emb.get_rows(&sub_idxs);
                let (sel_local, sel_sc) =
                    Self::mmr_select_indices(&sub_scores, &sub_embs, opts.diversity, pre_pos.len());
                sel_local
                    .into_iter()
                    .zip(sel_sc)
                    .map(|(li, sc)| (pre_pos[li], sc))
                    .collect()
            } else {
                pre_pos.into_iter().map(|p| (p, scores[p])).collect()
            };

            let mut out = Vec::with_capacity(opts.limit);
            let mut art_counts: HashMap<String, usize> = HashMap::new();
            let mut seen_stems: HashSet<(String, String)> = HashSet::new();
            let mut seen_canon: HashSet<String> = HashSet::new();
            let mut accepted_arts: Vec<String> = Vec::new();
            let mut related_slots = 0usize;

            for (pos_j, eff_sc) in ordered_pos {
                if out.len() >= opts.limit {
                    break;
                }
                let aid = self.album_ids.get_id(idxs[pos_j]);
                let Some(am) = self.metadata.get_album(&aid) else {
                    continue;
                };
                let canon = am.canonical_album_id.as_deref().unwrap_or(&aid);
                if opts.deduplicate_editions && seen_canon.contains(canon) {
                    continue;
                }
                let prim_art = am.artist_ids.first().cloned().unwrap_or_default();
                let (stem, _) = normalize_title_stem(&am.title);
                if opts.deduplicate_editions
                    && !stem.is_empty()
                    && seen_stems.contains(&(prim_art.clone(), stem.clone()))
                {
                    continue;
                }
                if opts.max_per_artist > 0
                    && !prim_art.is_empty()
                    && art_counts.get(&prim_art).copied().unwrap_or(0) >= opts.max_per_artist
                {
                    continue;
                }
                if !prim_art.is_empty() {
                    let mut is_alias = false;
                    let mut is_rel = false;
                    for prev in &accepted_arts {
                        if prev != &prim_art {
                            if self.artist_graph.is_self_alias(prev, &prim_art) {
                                is_alias = true;
                                break;
                            }
                            if self.artist_graph.is_related_project(prev, &prim_art) {
                                is_rel = true;
                            }
                        }
                    }
                    if is_alias || (is_rel && related_slots >= 1) {
                        continue;
                    }
                    if is_rel {
                        related_slots += 1;
                    }
                }

                seen_canon.insert(canon.to_string());
                if !stem.is_empty() {
                    seen_stems.insert((prim_art.clone(), stem));
                }
                if !prim_art.is_empty() {
                    *art_counts.entry(prim_art.clone()).or_insert(0) += 1;
                    accepted_arts.push(prim_art);
                }

                let display_title = if studio_lp_mode {
                    clean_album_display_title(&am.title)
                } else {
                    am.title.clone()
                };
                out.push(ReleaseGroupItem {
                    release_group_mbid: aid.clone(),
                    upc: am.upc.clone(),
                    title: display_title,
                    artist: am.artist.clone(),
                    artist_mbids: am.artist_ids.clone(),
                    primary_type: am.album_type.clone(),
                    total_tracks: am.total_tracks,
                    release_year: am.release_year,
                    label: am.label.clone(),
                    cohesion: am.cohesion,
                    score: (eff_sc * 100_000.0).round() / 100_000.0,
                });
            }
            out
        };

        let mut release_groups = collect(true);
        if release_groups.len() < opts.limit {
            let relaxed = collect(false);
            let have: HashSet<String> = release_groups
                .iter()
                .map(|a| a.release_group_mbid.clone())
                .collect();
            for item in relaxed {
                if release_groups.len() >= opts.limit {
                    break;
                }
                if !have.contains(&item.release_group_mbid) {
                    release_groups.push(item);
                }
            }
        }

        Ok(ReleaseGroupRecommendationResponse {
            model_version: self.model_version.clone(),
            resolved_seeds: resolved_info,
            unresolved_seeds: unresolved,
            release_groups,
        })
    }

    /// Recommend artists from multi-entity weighted seeds, cold-start recordings,
    /// and/or a stateless multi-interest [`TasteProfile`].
    pub fn recommend_artists(
        &self,
        seeds: &[SeedSpec],
        cold_recordings: &[ColdRecordingSeed],
        opts: &ArtistRecommendOptions,
    ) -> Result<ArtistRecommendationResponse> {
        let (query_opt, pos, neg, resolved_info, unresolved, boost_profile, is_seedless_profile) =
            self.resolve_seeds_or_profile(seeds, cold_recordings, opts.profile.as_ref())?;
        let Some(query) = query_opt else {
            return Ok(ArtistRecommendationResponse {
                model_version: self.model_version.clone(),
                resolved_seeds: resolved_info,
                unresolved_seeds: unresolved,
                artists: Vec::new(),
            });
        };

        let mut excluded: HashSet<String> = HashSet::new();
        let mut seed_artist_ids: Vec<String> = Vec::new();
        let mut seed_followers: Vec<i64> = Vec::new();
        let mut seed_pops: Vec<i64> = Vec::new();
        let mut seed_genres_exact: HashSet<String> = HashSet::new();
        let mut seed_genre_tokens: HashSet<String> = HashSet::new();
        let mut seed_musicology: HashMap<String, f64> = HashMap::new();

        for ex in &opts.exclude_artist_mbids {
            excluded.insert(ex.clone());
            if let Some(c) = self.resolve_artist_id(ex) {
                excluded.insert(c);
            }
        }
        let add_genres =
            |genres: &[String], exact: &mut HashSet<String>, tokens: &mut HashSet<String>| {
                for g in genres {
                    let gl = g.trim().to_lowercase();
                    if gl.is_empty() {
                        continue;
                    }
                    exact.insert(gl.clone());
                    for w in gl.replace('-', " ").split_whitespace() {
                        if w.len() >= 3 && !matches!(w, "pop" | "new" | "the" | "and" | "modern") {
                            tokens.insert(w.to_string());
                        }
                    }
                }
            };

        for rs in pos.iter().chain(neg.iter()) {
            let is_pos = rs.weight > 0.0;
            if let Some(ref rid) = rs.resolved_entity_id {
                let target_aid = match rs.seed_type {
                    SeedType::Artist | SeedType::ColdRecording => {
                        excluded.insert(rid.clone());
                        Some(rid.clone())
                    }
                    SeedType::ReleaseGroup => self
                        .metadata
                        .get_album(rid)
                        .and_then(|a| a.artist_ids.first().cloned()),
                    SeedType::Recording => self
                        .metadata
                        .get_track(rid)
                        .and_then(|t| t.artist_ids.first().cloned()),
                    _ => None,
                };
                if let Some(aid) = target_aid {
                    seed_artist_ids.push(aid.clone());
                    if is_pos && let Some(am) = self.metadata.get_artist(&aid) {
                        if let Some(f) = am.followers_total {
                            seed_followers.push(f);
                        }
                        if let Some(p) = am.popularity {
                            seed_pops.push(p);
                        }
                        add_genres(&am.genres, &mut seed_genres_exact, &mut seed_genre_tokens);
                        if let Some(ref mus) = am.musicology {
                            for (k, &v) in mus {
                                *seed_musicology.entry(k.clone()).or_insert(0.0) += v;
                            }
                        }
                    }
                }
            }
        }

        let mut eff_min_fol = opts.min_followers;
        let mut eff_min_pop = 0i64;
        let mut min_prim_tracks = 0i64;
        if opts.peer_scale {
            if let Some(&ref_fol) = seed_followers.iter().min() {
                if ref_fol >= 50_000 {
                    eff_min_fol =
                        eff_min_fol.max(((ref_fol as f64 * 0.02) as i64).clamp(10_000, 150_000));
                    min_prim_tracks = 8;
                } else {
                    eff_min_fol = eff_min_fol.max(250);
                    min_prim_tracks = 5;
                }
            } else if is_seedless_profile {
                eff_min_fol = eff_min_fol.max(1000);
                min_prim_tracks = 5;
            } else {
                eff_min_fol = eff_min_fol.max(250);
            }
            if let Some(&min_p) = seed_pops.iter().min()
                && min_p >= 42
            {
                eff_min_pop = ((min_p as f64 * 0.45) as i64).clamp(20, 35);
            }
        }

        let cand_k = self.artist_ids.len().min(
            if eff_min_fol > 0 || eff_min_pop > 0 || min_prim_tracks > 0 {
                (opts.limit * 60).max(1200)
            } else {
                (opts.limit * 10).max(1200)
            } + opts.exclude_artist_mbids.len().min(1500),
        );
        let (idxs, base_scores) =
            self.search_ann(&query, &pos, &self.artist_emb, &self.artist_ann, cand_k)?;
        if idxs.is_empty() {
            return Ok(ArtistRecommendationResponse {
                model_version: self.model_version.clone(),
                resolved_seeds: resolved_info,
                unresolved_seeds: unresolved,
                artists: Vec::new(),
            });
        }

        let mut scores = if is_seedless_profile {
            self.score_profile_and_neg(
                &self.artist_emb,
                &self.bg_artist_idxs,
                &idxs,
                &pos,
                &neg,
                0.65,
                0.12,
            )
        } else if pos.len() > 1 || !neg.is_empty() {
            self.score_multi_and_neg(
                &base_scores,
                &self.artist_emb,
                &idxs,
                &pos,
                &neg,
                opts.lse_temp,
                0.65,
                0.12,
            )
        } else {
            base_scores
        };
        if let Some((ref p_vecs, ref p_ws)) = boost_profile {
            Self::apply_profile_boost(
                &mut scores,
                &self.artist_emb,
                &self.bg_artist_idxs,
                &idxs,
                p_vecs,
                p_ws,
                opts.personalization,
            );
        }

        if opts.peer_scale
            && (is_seedless_profile
                || !seed_pops.is_empty()
                || !seed_genre_tokens.is_empty()
                || !seed_musicology.is_empty())
        {
            for (j, &raw_idx) in idxs.iter().enumerate() {
                let aid = self.artist_ids.get_id(raw_idx);
                if let Some(am) = self.metadata.get_artist(&aid) {
                    if let Some(ap) = am.popularity {
                        scores[j] += 0.030 * ((ap as f32).min(65.0) / 65.0);
                    }
                    if let Some(acc) = am.acclaim {
                        scores[j] += 0.032 * (acc as f32);
                    }
                    if !seed_musicology.is_empty() {
                        scores[j] +=
                            0.045 * musicology_overlap(&seed_musicology, am.musicology.as_ref());
                    }
                    if !seed_genre_tokens.is_empty() && !am.genres.is_empty() {
                        let mut c_ex = HashSet::new();
                        let mut c_tk = HashSet::new();
                        add_genres(&am.genres, &mut c_ex, &mut c_tk);
                        let denom_ex = seed_genres_exact.len().min(c_ex.len()).max(1) as f32;
                        let ex_ov = seed_genres_exact.intersection(&c_ex).count() as f32 / denom_ex;
                        let denom_tk = seed_genre_tokens.len().min(c_tk.len()).max(1) as f32;
                        let tk_ov = seed_genre_tokens.intersection(&c_tk).count() as f32 / denom_tk;
                        scores[j] += 0.035 * ex_ov + 0.025 * tk_ov;
                    }
                }
            }
        }

        let max_related = if opts.limit <= 6 { 1usize } else { 2usize };

        let collect = |strict: bool| -> Vec<ArtistItem> {
            let mut pre_pos = Vec::new();
            for (pos_j, &raw_idx) in idxs.iter().enumerate() {
                let aid = self.artist_ids.get_id(raw_idx);
                if excluded.contains(&aid) {
                    continue;
                }
                if seed_artist_ids
                    .iter()
                    .any(|s| self.artist_graph.is_self_alias(s, &aid))
                {
                    continue;
                }
                let Some(am) = self.metadata.get_artist(&aid) else {
                    continue;
                };
                if is_placeholder_name(&am.name) || is_non_music_title(&am.name) {
                    continue;
                }
                if strict {
                    if eff_min_fol > 0 && am.followers_total.unwrap_or(0) < eff_min_fol {
                        continue;
                    }
                    if eff_min_pop > 0 && am.popularity.unwrap_or(0) < eff_min_pop {
                        continue;
                    }
                    if min_prim_tracks > 0 && am.primary_track_count.unwrap_or(0) < min_prim_tracks
                    {
                        continue;
                    }
                }
                pre_pos.push(pos_j);
            }

            pre_pos.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
            let mmr_pool = pre_pos.len().min((opts.limit * 8).max(160));
            pre_pos.truncate(mmr_pool);

            let ordered_pos: Vec<(usize, f32)> = if opts.diversity > 0.0 && pre_pos.len() > 1 {
                let sub_scores: Vec<f32> = pre_pos.iter().map(|&p| scores[p]).collect();
                let sub_idxs: Vec<usize> = pre_pos.iter().map(|&p| idxs[p]).collect();
                let sub_embs = self.artist_emb.get_rows(&sub_idxs);
                let (sel_local, sel_sc) =
                    Self::mmr_select_indices(&sub_scores, &sub_embs, opts.diversity, pre_pos.len());
                sel_local
                    .into_iter()
                    .zip(sel_sc)
                    .map(|(li, sc)| (pre_pos[li], sc))
                    .collect()
            } else {
                pre_pos.into_iter().map(|p| (p, scores[p])).collect()
            };

            let mut out = Vec::with_capacity(opts.limit);
            let mut seen_names: HashSet<String> = HashSet::new();
            let mut accepted_ids: Vec<String> = Vec::new();
            let mut related_slots = 0usize;

            for (pos_j, eff_sc) in ordered_pos {
                if out.len() >= opts.limit {
                    break;
                }
                let aid = self.artist_ids.get_id(idxs[pos_j]);
                let Some(am) = self.metadata.get_artist(&aid) else {
                    continue;
                };
                let nk = am.name.trim().to_lowercase();
                if seen_names.contains(&nk) {
                    continue;
                }
                let mut is_alias = false;
                let mut is_rel = false;
                for prev in accepted_ids.iter().chain(seed_artist_ids.iter()) {
                    if prev != &aid {
                        if self.artist_graph.is_self_alias(prev, &aid) {
                            is_alias = true;
                            break;
                        }
                        if self.artist_graph.is_related_project(prev, &aid) {
                            is_rel = true;
                        }
                    }
                }
                if is_alias || (is_rel && related_slots >= max_related) {
                    continue;
                }
                if is_rel {
                    related_slots += 1;
                }

                seen_names.insert(nk);
                accepted_ids.push(aid.clone());
                out.push(ArtistItem {
                    artist_mbid: aid.clone(),
                    name: am.name.clone(),
                    genres: am.genres.clone(),
                    followers: am.followers_total,
                    score: (eff_sc * 100_000.0).round() / 100_000.0,
                });
            }
            out
        };

        let mut artists = collect(true);
        if artists.len() < opts.limit {
            let relaxed = collect(false);
            let have: HashSet<String> = artists.iter().map(|a| a.artist_mbid.clone()).collect();
            for item in relaxed {
                if artists.len() >= opts.limit {
                    break;
                }
                if !have.contains(&item.artist_mbid) {
                    artists.push(item);
                }
            }
        }

        Ok(ArtistRecommendationResponse {
            model_version: self.model_version.clone(),
            resolved_seeds: resolved_info,
            unresolved_seeds: unresolved,
            artists,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn score_rows_with_bg(
        &self,
        table: &EmbeddingTable,
        bg_idxs: &[usize],
        cand_idxs: &[usize],
        q_vec: &[f32],
        pos: &[ResolvedSeed],
        neg: &[ResolvedSeed],
        opts: &RerankOptions,
    ) -> TableRowScores {
        if cand_idxs.is_empty() {
            return TableRowScores {
                scores: Vec::new(),
                bg_mean: 0.0,
                bg_std: 1.0,
            };
        }

        let is_seedless_profile =
            !pos.is_empty() && pos.iter().all(|p| p.seed_type == SeedType::ProfileCenter);
        if is_seedless_profile {
            let (bg_mean, bg_std) = if !bg_idxs.is_empty() {
                let bg_scores = self.score_profile_and_neg(
                    table,
                    bg_idxs,
                    bg_idxs,
                    pos,
                    neg,
                    opts.neg_beta,
                    opts.neg_tau,
                );
                mean_std(&bg_scores)
            } else {
                (0.0, 1.0)
            };
            let scores = self.score_profile_and_neg(
                table,
                bg_idxs,
                cand_idxs,
                pos,
                neg,
                opts.neg_beta,
                opts.neg_tau,
            );
            return TableRowScores {
                scores,
                bg_mean,
                bg_std,
            };
        }

        let ent_pos: Vec<&ResolvedSeed> = pos.iter().filter(|r| r.basis != "mood").collect();
        let mood_pos: Vec<&ResolvedSeed> = pos.iter().filter(|r| r.basis == "mood").collect();
        let has_both = !ent_pos.is_empty() && !mood_pos.is_empty();

        let mood_comb: Option<Vec<f32>> = if has_both {
            let mut m_vec = vec![0.0f32; self.dim];
            for r in &mood_pos {
                for (a, &b) in m_vec.iter_mut().zip(r.vector.iter()) {
                    *a += r.weight * b;
                }
            }
            l2_normalize_inplace(&mut m_vec);
            Some(m_vec)
        } else {
            None
        };

        let mut all_q: Vec<&[f32]> = Vec::new();
        let (ent_start, mood_comb_idx, use_lse) = if let Some(ref mv) = mood_comb {
            let start = all_q.len();
            for r in &ent_pos {
                all_q.push(r.vector.as_slice());
            }
            let m_idx = all_q.len();
            all_q.push(mv.as_slice());
            (start, Some(m_idx), false)
        } else {
            all_q.push(q_vec);
            let use_lse = pos.len() > 1;
            if use_lse {
                for r in pos {
                    all_q.push(r.vector.as_slice());
                }
            }
            (0usize, None, use_lse)
        };
        let neg_offset = all_q.len();
        for r in neg {
            all_q.push(r.vector.as_slice());
        }

        let score_group_lse =
            |dots: &[Vec<f32>], group: &[&ResolvedSeed], start: usize| -> Vec<f32> {
                let n = dots[start].len();
                if group.len() == 1 {
                    return dots[start].clone();
                }
                let w_sum: f32 = group.iter().map(|r| r.weight).sum::<f32>().max(1e-8);
                let mut out = Vec::with_capacity(n);
                #[allow(clippy::needless_range_loop)]
                for i in 0..n {
                    let mut m = f32::NEG_INFINITY;
                    for g_i in 0..group.len() {
                        let v = dots[start + g_i][i] * opts.lse_temp;
                        if v > m {
                            m = v;
                        }
                    }
                    let mut acc = 0.0f32;
                    for (g_i, rs) in group.iter().enumerate() {
                        acc +=
                            (rs.weight / w_sum) * (dots[start + g_i][i] * opts.lse_temp - m).exp();
                    }
                    out.push((m + acc.max(1e-12).ln()) / opts.lse_temp);
                }
                out
            };

        // Peer-scale entity+mood calibration and background (mu, sigma) computed once on the fixed
        // background sample so normalization is invariant to candidate pool size or composition.
        let bg_dots = if bg_idxs.is_empty() {
            Vec::new()
        } else {
            table.dot_subset_multi(bg_idxs, &all_q)
        };

        let mood_cal: Option<(f32, f32, f32, f32, f32)> = if let Some(m_idx) = mood_comb_idx {
            let w_e: f32 = ent_pos.iter().map(|r| r.weight).sum();
            let w_m: f32 = mood_pos.iter().map(|r| r.weight).sum();
            let alpha = (0.48 * w_m / (w_e + w_m)).min(0.34);
            if !bg_dots.is_empty() {
                let bg_e = score_group_lse(&bg_dots, &ent_pos, ent_start);
                let bg_m = &bg_dots[m_idx];
                let (mean_e, std_e) = mean_std(&bg_e);
                let (mean_m, std_m) = mean_std(bg_m);
                Some((alpha, mean_e, std_e, mean_m, std_m))
            } else {
                Some((alpha, 0.0, 1.0, 0.0, 1.0))
            }
        } else {
            None
        };

        let combine_dots = |dots: &[Vec<f32>]| -> Vec<f32> {
            let n = dots[0].len();
            let mut out = if let (Some(m_idx), Some((alpha, mean_e, std_e, mean_m, std_m))) =
                (mood_comb_idx, mood_cal)
            {
                let ent_s = score_group_lse(dots, &ent_pos, ent_start);
                let mood_s = &dots[m_idx];
                ent_s
                    .iter()
                    .zip(mood_s.iter())
                    .map(|(&es, &ms)| {
                        let ms_adj = mean_e + (ms - mean_m) * (std_e / std_m);
                        (1.0 - alpha) * es + alpha * ms_adj
                    })
                    .collect()
            } else {
                let pos_w_sum: f32 = if use_lse {
                    pos.iter().map(|r| r.weight).sum::<f32>().max(1e-8)
                } else {
                    1.0
                };
                let mut scores = Vec::with_capacity(n);
                for (i, &base) in dots[0].iter().enumerate() {
                    let mut s = base;
                    if use_lse {
                        let mut m = f32::NEG_INFINITY;
                        for p in 0..pos.len() {
                            let v = dots[1 + p][i] * opts.lse_temp;
                            if v > m {
                                m = v;
                            }
                        }
                        let mut acc = 0.0f32;
                        for (p, rs) in pos.iter().enumerate() {
                            acc += (rs.weight / pos_w_sum)
                                * (dots[1 + p][i] * opts.lse_temp - m).exp();
                        }
                        let lse = (m + acc.max(1e-12).ln()) / opts.lse_temp;
                        s = 0.5 * s + 0.5 * lse;
                    }
                    scores.push(s);
                }
                scores
            };

            if !neg.is_empty() {
                for (i, s) in out.iter_mut().enumerate() {
                    *s -= compute_negative_penalty(
                        neg,
                        |k| dots[neg_offset + k][i],
                        opts.neg_beta,
                        opts.neg_tau,
                    );
                }
            }
            out
        };

        let profile_boost = if opts.personalization.clamp(0.0, 0.6) > 1e-5 {
            self.validate_profile(opts.profile.as_ref()).ok().flatten()
        } else {
            None
        };

        let (bg_mean, bg_std) = if !bg_dots.is_empty() {
            let mut bg_scores = combine_dots(&bg_dots);
            if let Some((ref p_vecs, ref p_ws)) = profile_boost {
                Self::apply_profile_boost(
                    &mut bg_scores,
                    table,
                    bg_idxs,
                    bg_idxs,
                    p_vecs,
                    p_ws,
                    opts.personalization,
                );
            }
            mean_std(&bg_scores)
        } else {
            (0.0, 1.0)
        };

        let cand_dots = table.dot_subset_multi(cand_idxs, &all_q);
        let mut scores = combine_dots(&cand_dots);
        if let Some((ref p_vecs, ref p_ws)) = profile_boost {
            Self::apply_profile_boost(
                &mut scores,
                table,
                bg_idxs,
                cand_idxs,
                p_vecs,
                p_ws,
                opts.personalization,
            );
        }

        TableRowScores {
            scores,
            bg_mean,
            bg_std,
        }
    }

    /// Rerank a caller-supplied list of candidate recordings (MBIDs or ISRCs) against weighted seeds.
    pub fn rerank_recordings(
        &self,
        candidates: &[String],
        seeds: &[SeedSpec],
        cold_recordings: &[ColdRecordingSeed],
        opts: &RerankOptions,
    ) -> Result<RerankRecordingsResponse> {
        let (q_opt, pos, neg, resolved_info, unresolved_seeds, _boost_profile, is_seedless_profile) =
            self.resolve_seeds_or_profile(seeds, cold_recordings, opts.profile.as_ref())?;
        let basis = if is_seedless_profile {
            "profile".to_string()
        } else if resolved_info.len() == 1 {
            resolved_info[0].basis.clone()
        } else if !resolved_info.is_empty() {
            "multi_seed".to_string()
        } else {
            "none".to_string()
        };

        let mut seen = HashSet::new();
        let mut cand_idxs = Vec::new();
        let mut cand_ids = Vec::new();
        let mut unresolved_candidates = Vec::new();
        for raw in candidates {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(tid) = self.resolve_track_id(trimmed)
                && let Some(idx) = self.track_ids.get_index(&tid)
            {
                if seen.insert(idx) {
                    cand_idxs.push(idx);
                    cand_ids.push(tid);
                }
            } else {
                unresolved_candidates.push(trimmed.to_string());
            }
        }

        let Some(q_vec) = q_opt else {
            return Ok(RerankRecordingsResponse {
                model_version: self.model_version.clone(),
                basis,
                resolved_seeds: resolved_info,
                unresolved_seeds,
                unresolved_candidates,
                recordings: Vec::new(),
            });
        };
        if cand_idxs.is_empty() {
            return Ok(RerankRecordingsResponse {
                model_version: self.model_version.clone(),
                basis,
                resolved_seeds: resolved_info,
                unresolved_seeds,
                unresolved_candidates,
                recordings: Vec::new(),
            });
        }

        let mut raw_scores = self
            .score_rows_with_bg(
                &self.track_emb,
                &self.bg_track_idxs,
                &cand_idxs,
                &q_vec,
                &pos,
                &neg,
                opts,
            )
            .scores;

        let needs_meta_upfront = opts.novelty.abs() > 1e-6 || opts.max_per_artist > 0;

        let mut kept: Vec<(usize, String, f32, Option<Arc<crate::sqlite::TrackMeta>>)> =
            Vec::with_capacity(cand_idxs.len());
        for i in 0..cand_idxs.len() {
            let tm = if needs_meta_upfront {
                self.metadata.get_track(&cand_ids[i])
            } else {
                None
            };
            if opts.novelty.abs() > 1e-6
                && let Some(ref m) = tm
            {
                let pop_n = (((m.popularity.max(0) as f32) + 1.0).ln() / 9.5).clamp(0.0, 1.0);
                raw_scores[i] += -opts.novelty * 0.12 * (pop_n - 0.5) + 0.05 * m.acclaim;
            }
            kept.push((cand_idxs[i], cand_ids[i].clone(), raw_scores[i], tm));
        }
        kept.sort_by(|a, b| b.2.total_cmp(&a.2));

        // Optional max_per_artist cap
        if opts.max_per_artist > 0 {
            let mut art_counts: HashMap<String, usize> = HashMap::new();
            kept.retain(|(_, _, _, tm)| {
                let primary = tm
                    .as_ref()
                    .and_then(|m| m.artist_ids.first().cloned())
                    .unwrap_or_default();
                if primary.is_empty() {
                    return true;
                }
                let c = art_counts.entry(primary).or_insert(0);
                if *c >= opts.max_per_artist {
                    false
                } else {
                    *c += 1;
                    true
                }
            });
        }

        let limit = opts.limit.unwrap_or(kept.len()).min(kept.len());
        let final_order: Vec<(usize, f32)> = if opts.diversity > 1e-4 && limit > 1 {
            let mmr_cap = (limit.saturating_mul(8)).max(250).min(kept.len());
            let pool_idxs: Vec<usize> = kept[..mmr_cap].iter().map(|x| x.0).collect();
            let pool_scores: Vec<f32> = kept[..mmr_cap].iter().map(|x| x.2).collect();
            let pool_embs = self.track_emb.get_rows(&pool_idxs);
            let (sel, sc) =
                Self::mmr_select_indices(&pool_scores, &pool_embs, opts.diversity, limit);
            sel.into_iter().zip(sc).collect()
        } else {
            (0..limit).map(|i| (i, kept[i].2)).collect()
        };

        let recordings = final_order
            .into_iter()
            .map(|(k_i, score)| {
                let (_, ref tid, _, ref cached_tm) = kept[k_i];
                let fetched_tm;
                let tm = if cached_tm.is_some() {
                    cached_tm
                } else {
                    fetched_tm = self.metadata.get_track(tid);
                    &fetched_tm
                };
                let (title, artists, rg_mbid, rg_title, isrc, work_mbid, genres) =
                    if let Some(m) = tm {
                        let artists: Vec<ArtistRef> = m
                            .artist_ids
                            .iter()
                            .enumerate()
                            .map(|(j, aid)| ArtistRef {
                                artist_mbid: aid.clone(),
                                name: m.artist_names.get(j).cloned().unwrap_or_default(),
                            })
                            .collect();
                        (
                            m.title.clone(),
                            artists,
                            m.album_id.clone(),
                            m.album_title.clone(),
                            m.isrc.clone(),
                            m.work_id.clone(),
                            m.genres.clone(),
                        )
                    } else {
                        (
                            String::new(),
                            Vec::new(),
                            None,
                            String::new(),
                            None,
                            None,
                            Vec::new(),
                        )
                    };
                RecordingItem {
                    recording_mbid: tid.clone(),
                    isrc,
                    work_mbid,
                    title,
                    artists,
                    release_group_mbid: rg_mbid,
                    release_group_title: rg_title,
                    genres,
                    score: (score * 10_000.0).round() / 10_000.0,
                }
            })
            .collect();

        Ok(RerankRecordingsResponse {
            model_version: self.model_version.clone(),
            basis,
            resolved_seeds: resolved_info,
            unresolved_seeds,
            unresolved_candidates,
            recordings,
        })
    }

    /// Rerank a caller-supplied list of candidate release groups (MBIDs or UPCs) against weighted seeds.
    pub fn rerank_release_groups(
        &self,
        candidates: &[String],
        seeds: &[SeedSpec],
        cold_recordings: &[ColdRecordingSeed],
        opts: &RerankOptions,
    ) -> Result<RerankReleaseGroupsResponse> {
        let (
            q_opt,
            pos,
            neg,
            resolved_info,
            unresolved_seeds,
            _boost_profile,
            _is_seedless_profile,
        ) = self.resolve_seeds_or_profile(seeds, cold_recordings, opts.profile.as_ref())?;

        let mut seen = HashSet::new();
        let mut cand_idxs = Vec::new();
        let mut cand_ids = Vec::new();
        let mut unresolved_candidates = Vec::new();
        for raw in candidates {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(aid) = self.resolve_album_id(trimmed)
                && let Some(idx) = self.album_ids.get_index(&aid)
            {
                if seen.insert(idx) {
                    cand_idxs.push(idx);
                    cand_ids.push(aid);
                }
            } else {
                unresolved_candidates.push(trimmed.to_string());
            }
        }

        let Some(q_vec) = q_opt else {
            return Ok(RerankReleaseGroupsResponse {
                model_version: self.model_version.clone(),
                resolved_seeds: resolved_info,
                unresolved_seeds,
                unresolved_candidates,
                release_groups: Vec::new(),
            });
        };
        if cand_idxs.is_empty() {
            return Ok(RerankReleaseGroupsResponse {
                model_version: self.model_version.clone(),
                resolved_seeds: resolved_info,
                unresolved_seeds,
                unresolved_candidates,
                release_groups: Vec::new(),
            });
        }

        let scores = self
            .score_rows_with_bg(
                &self.album_emb,
                &self.bg_album_idxs,
                &cand_idxs,
                &q_vec,
                &pos,
                &neg,
                opts,
            )
            .scores;

        let needs_meta_upfront = opts.max_per_artist > 0;
        let mut kept: Vec<(usize, String, f32, Option<Arc<crate::sqlite::AlbumMeta>>)> = (0
            ..cand_idxs.len())
            .map(|i| {
                let am = if needs_meta_upfront {
                    self.metadata.get_album(&cand_ids[i])
                } else {
                    None
                };
                (cand_idxs[i], cand_ids[i].clone(), scores[i], am)
            })
            .collect();
        kept.sort_by(|a, b| b.2.total_cmp(&a.2));

        if opts.max_per_artist > 0 {
            let mut art_counts: HashMap<String, usize> = HashMap::new();
            kept.retain(|(_, _, _, am)| {
                let primary = am
                    .as_ref()
                    .and_then(|m| m.artist_ids.first().cloned())
                    .unwrap_or_default();
                if primary.is_empty() {
                    return true;
                }
                let c = art_counts.entry(primary).or_insert(0);
                if *c >= opts.max_per_artist {
                    false
                } else {
                    *c += 1;
                    true
                }
            });
        }

        let limit = opts.limit.unwrap_or(kept.len()).min(kept.len());
        let final_order: Vec<(usize, f32)> = if opts.diversity > 1e-4 && limit > 1 {
            let mmr_cap = (limit.saturating_mul(8)).max(250).min(kept.len());
            let pool_idxs: Vec<usize> = kept[..mmr_cap].iter().map(|x| x.0).collect();
            let pool_scores: Vec<f32> = kept[..mmr_cap].iter().map(|x| x.2).collect();
            let pool_embs = self.album_emb.get_rows(&pool_idxs);
            let (sel, sc) =
                Self::mmr_select_indices(&pool_scores, &pool_embs, opts.diversity, limit);
            sel.into_iter().zip(sc).collect()
        } else {
            (0..limit).map(|i| (i, kept[i].2)).collect()
        };

        let release_groups = final_order
            .into_iter()
            .map(|(k_i, score)| {
                let (_, ref aid, _, ref cached_am) = kept[k_i];
                let fetched_am;
                let am = if cached_am.is_some() {
                    cached_am
                } else {
                    fetched_am = self.metadata.get_album(aid);
                    &fetched_am
                };
                let (
                    title,
                    artist,
                    artist_mbids,
                    primary_type,
                    total_tracks,
                    release_year,
                    label,
                    upc,
                    cohesion,
                ) = if let Some(m) = am {
                    (
                        clean_album_display_title(&m.title),
                        m.artist.clone(),
                        m.artist_ids.clone(),
                        m.album_type.clone(),
                        m.total_tracks,
                        m.release_year,
                        m.label.clone(),
                        m.upc.clone(),
                        m.cohesion,
                    )
                } else {
                    (
                        String::new(),
                        String::new(),
                        Vec::new(),
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                    )
                };
                ReleaseGroupItem {
                    release_group_mbid: aid.clone(),
                    upc,
                    title,
                    artist,
                    artist_mbids,
                    primary_type,
                    total_tracks,
                    release_year,
                    label,
                    cohesion,
                    score: (score * 10_000.0).round() / 10_000.0,
                }
            })
            .collect();

        Ok(RerankReleaseGroupsResponse {
            model_version: self.model_version.clone(),
            resolved_seeds: resolved_info,
            unresolved_seeds,
            unresolved_candidates,
            release_groups,
        })
    }

    /// Rerank a caller-supplied list of candidate artists (MBIDs or names) against weighted seeds.
    pub fn rerank_artists(
        &self,
        candidates: &[String],
        seeds: &[SeedSpec],
        cold_recordings: &[ColdRecordingSeed],
        opts: &RerankOptions,
    ) -> Result<RerankArtistsResponse> {
        let (
            q_opt,
            pos,
            neg,
            resolved_info,
            unresolved_seeds,
            _boost_profile,
            _is_seedless_profile,
        ) = self.resolve_seeds_or_profile(seeds, cold_recordings, opts.profile.as_ref())?;

        let mut seen = HashSet::new();
        let mut cand_idxs = Vec::new();
        let mut cand_ids = Vec::new();
        let mut unresolved_candidates = Vec::new();
        for raw in candidates {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(aid) = self.resolve_artist_id(trimmed)
                && let Some(idx) = self.artist_ids.get_index(&aid)
            {
                if seen.insert(idx) {
                    cand_idxs.push(idx);
                    cand_ids.push(aid);
                }
            } else {
                unresolved_candidates.push(trimmed.to_string());
            }
        }

        let Some(q_vec) = q_opt else {
            return Ok(RerankArtistsResponse {
                model_version: self.model_version.clone(),
                resolved_seeds: resolved_info,
                unresolved_seeds,
                unresolved_candidates,
                artists: Vec::new(),
            });
        };
        if cand_idxs.is_empty() {
            return Ok(RerankArtistsResponse {
                model_version: self.model_version.clone(),
                resolved_seeds: resolved_info,
                unresolved_seeds,
                unresolved_candidates,
                artists: Vec::new(),
            });
        }

        let scores = self
            .score_rows_with_bg(
                &self.artist_emb,
                &self.bg_artist_idxs,
                &cand_idxs,
                &q_vec,
                &pos,
                &neg,
                opts,
            )
            .scores;

        let mut kept: Vec<(usize, String, f32)> = (0..cand_idxs.len())
            .map(|i| (cand_idxs[i], cand_ids[i].clone(), scores[i]))
            .collect();
        kept.sort_by(|a, b| b.2.total_cmp(&a.2));

        let limit = opts.limit.unwrap_or(kept.len()).min(kept.len());
        let final_order: Vec<(usize, f32)> = if opts.diversity > 1e-4 && limit > 1 {
            let mmr_cap = (limit.saturating_mul(8)).max(250).min(kept.len());
            let pool_idxs: Vec<usize> = kept[..mmr_cap].iter().map(|x| x.0).collect();
            let pool_scores: Vec<f32> = kept[..mmr_cap].iter().map(|x| x.2).collect();
            let pool_embs = self.artist_emb.get_rows(&pool_idxs);
            let (sel, sc) =
                Self::mmr_select_indices(&pool_scores, &pool_embs, opts.diversity, limit);
            sel.into_iter().zip(sc).collect()
        } else {
            (0..limit).map(|i| (i, kept[i].2)).collect()
        };

        let artists = final_order
            .into_iter()
            .map(|(k_i, score)| {
                let (_, ref aid, _) = kept[k_i];
                let (name, genres, followers) = if let Some(m) = self.metadata.get_artist(aid) {
                    (m.name.clone(), m.genres.clone(), m.followers_total)
                } else {
                    (String::new(), Vec::new(), None)
                };
                ArtistItem {
                    artist_mbid: aid.clone(),
                    name,
                    genres,
                    followers,
                    score: (score * 10_000.0).round() / 10_000.0,
                }
            })
            .collect();

        Ok(RerankArtistsResponse {
            model_version: self.model_version.clone(),
            resolved_seeds: resolved_info,
            unresolved_seeds,
            unresolved_candidates,
            artists,
        })
    }
}

fn mean_std(vals: &[f32]) -> (f32, f32) {
    if vals.is_empty() {
        return (0.0, 1.0);
    }
    let n = vals.len() as f32;
    let mean = vals.iter().sum::<f32>() / n;
    let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / n;
    (mean, var.sqrt().max(1e-4))
}

/// Remove only the positive projection along each negative seed so strong negative
/// weights or multiple skips never flip the query vector into an antipode.
fn apply_orthogonal_negative_projection(q: &mut [f32], neg: &[ResolvedSeed]) {
    for r in neg {
        let proj: f32 = q.iter().zip(r.vector.iter()).map(|(&a, &b)| a * b).sum();
        if proj > 0.0 {
            let strength = (r.weight.abs() * 0.45).min(0.95);
            let coeff = strength * proj;
            for (a, &b) in q.iter_mut().zip(r.vector.iter()) {
                *a -= coeff * b;
            }
        }
    }
}

/// Compute bounded accumulated hinge penalty preserving absolute negative weight magnitude.
fn compute_negative_penalty<F>(neg: &[ResolvedSeed], sim_at: F, neg_beta: f32, neg_tau: f32) -> f32
where
    F: Fn(usize) -> f32,
{
    let mut penalty = 0.0f32;
    for (n_i, r) in neg.iter().enumerate() {
        let hinge = (sim_at(n_i) - neg_tau).max(0.0);
        if hinge > 0.0 {
            let w_scale = r.weight.abs().clamp(0.1, 2.5);
            penalty += neg_beta * w_scale * hinge;
        }
    }
    penalty.min(1.2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_seed(vec: Vec<f32>, weight: f32) -> ResolvedSeed {
        let mut v = vec;
        l2_normalize_inplace(&mut v);
        ResolvedSeed {
            vector: v,
            weight,
            basis: "recording".to_string(),
            exclude_track_id: None,
            resolved_entity_id: None,
            seed_type: SeedType::Recording,
            raw_value: String::new(),
        }
    }

    #[test]
    fn orthogonal_negative_projection_never_flips_to_antipode() {
        let pos = vec![1.0, 0.0, 0.0, 0.0];
        let mut q = pos.clone();
        // Partially aligned negative seed with huge weight (-10.0)
        let neg = vec![unit_seed(vec![0.8, 0.6, 0.0, 0.0], -10.0)];
        apply_orthogonal_negative_projection(&mut q, &neg);
        assert!(l2_normalize_inplace(&mut q));

        let dot_pos: f32 = q.iter().zip(pos.iter()).map(|(&a, &b)| a * b).sum();
        assert!(
            dot_pos > 0.0,
            "query flipped into antipode (dot_pos={dot_pos})"
        );
        let dot_neg: f32 = q
            .iter()
            .zip(neg[0].vector.iter())
            .map(|(&a, &b)| a * b)
            .sum();
        assert!(
            dot_neg < 0.1,
            "negative component should be strongly attenuated (dot_neg={dot_neg})"
        );
    }

    #[test]
    fn negative_penalty_preserves_weight_magnitude_and_accumulates() {
        let weak = vec![unit_seed(vec![1.0, 0.0], -0.2)];
        let strong = vec![unit_seed(vec![1.0, 0.0], -2.0)];
        let p_weak = compute_negative_penalty(&weak, |_| 0.6, 0.55, 0.15);
        let p_strong = compute_negative_penalty(&strong, |_| 0.6, 0.55, 0.15);
        assert!(
            p_strong > p_weak * 5.0,
            "strong negative weight should penalize proportionally more (weak={p_weak}, strong={p_strong})"
        );

        let two = vec![
            unit_seed(vec![1.0, 0.0], -1.0),
            unit_seed(vec![0.0, 1.0], -1.0),
        ];
        let p_one = compute_negative_penalty(&two[..1], |_| 0.5, 0.55, 0.15);
        let p_two = compute_negative_penalty(&two, |_| 0.5, 0.55, 0.15);
        assert!(
            p_two > p_one,
            "multiple matched negative seeds should accumulate (one={p_one}, two={p_two})"
        );
    }

    #[test]
    fn mmr_demotes_near_duplicate_in_favor_of_diverse_candidate() {
        let scores = vec![0.95, 0.94, 0.88];
        // Item 0 and 1 are identical; item 2 is orthogonal
        let embs = vec![
            vec![1.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
        ];
        let (sel_no_div, _) = RecommenderEngine::mmr_select_indices(&scores, &embs, 0.0, 2);
        assert_eq!(sel_no_div, vec![0, 1]);

        let (sel_div, _) = RecommenderEngine::mmr_select_indices(&scores, &embs, 0.8, 2);
        assert_eq!(
            sel_div,
            vec![0, 2],
            "high diversity should pick orthogonal item 2 over duplicate item 1"
        );
    }

    #[test]
    fn deterministic_sample_indices_covers_range_evenly() {
        assert_eq!(deterministic_sample_indices(4, 512), vec![0, 1, 2, 3]);
        let sampled = deterministic_sample_indices(10_000, 512);
        assert_eq!(sampled.len(), 512);
        assert_eq!(sampled[0], 0);
        assert!(*sampled.last().unwrap() < 10_000);
        assert!(sampled.windows(2).all(|w| w[0] < w[1]));
    }
}
