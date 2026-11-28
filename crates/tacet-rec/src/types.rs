use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WeightedSeed {
    pub value: String,
    #[serde(default = "default_weight")]
    pub weight: f32,
}

fn default_weight() -> f32 {
    1.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SeedType {
    Track,
    Album,
    Artist,
    Genre,
    Mood,
    ColdTrack,
}

impl SeedType {
    pub fn as_str(self) -> &'static str {
        match self {
            SeedType::Track => "track",
            SeedType::Album => "album",
            SeedType::Artist => "artist",
            SeedType::Genre => "genre",
            SeedType::Mood => "mood",
            SeedType::ColdTrack => "cold_track",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SeedSpec {
    pub entity_type: SeedType,
    pub value: String,
    pub weight: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ColdTrackSeed {
    pub artist_id: Option<String>,
    pub artist_name: Option<String>,
    pub title: Option<String>,
    #[serde(default)]
    pub genres: Vec<String>,
    pub duration_ms: Option<f64>,
    pub release_year: Option<i32>,
    pub explicit: Option<bool>,
    pub audio_features: Option<HashMap<String, f64>>,
    #[serde(default = "default_weight")]
    pub weight: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioFilters {
    pub min_tempo: Option<f32>,
    pub max_tempo: Option<f32>,
    pub min_energy: Option<f32>,
    pub max_energy: Option<f32>,
    pub min_danceability: Option<f32>,
    pub max_danceability: Option<f32>,
    pub min_valence: Option<f32>,
    pub max_valence: Option<f32>,
    pub min_acousticness: Option<f32>,
    pub max_acousticness: Option<f32>,
}

impl AudioFilters {
    pub fn is_active(&self) -> bool {
        self.min_tempo.is_some()
            || self.max_tempo.is_some()
            || self.min_energy.is_some()
            || self.max_energy.is_some()
            || self.min_danceability.is_some()
            || self.max_danceability.is_some()
            || self.min_valence.is_some()
            || self.max_valence.is_some()
            || self.min_acousticness.is_some()
            || self.max_acousticness.is_some()
    }

    pub fn validate(&self) -> Result<(), String> {
        let pairs = [
            ("minTempo", self.min_tempo, "maxTempo", self.max_tempo),
            ("minEnergy", self.min_energy, "maxEnergy", self.max_energy),
            (
                "minDanceability",
                self.min_danceability,
                "maxDanceability",
                self.max_danceability,
            ),
            (
                "minValence",
                self.min_valence,
                "maxValence",
                self.max_valence,
            ),
            (
                "minAcousticness",
                self.min_acousticness,
                "maxAcousticness",
                self.max_acousticness,
            ),
        ];
        for (lo_k, lo, hi_k, hi) in pairs {
            if let (Some(a), Some(b)) = (lo, hi)
                && a > b
            {
                return Err(format!("{lo_k} ({a}) must be <= {hi_k} ({b})"));
            }
        }
        Ok(())
    }

    pub fn matches(&self, af: Option<&HashMap<String, f32>>) -> bool {
        if !self.is_active() {
            return true;
        }
        let Some(af) = af else {
            return false;
        };
        let checks = [
            ("tempo", self.min_tempo, self.max_tempo),
            ("energy", self.min_energy, self.max_energy),
            ("danceability", self.min_danceability, self.max_danceability),
            ("valence", self.min_valence, self.max_valence),
            ("acousticness", self.min_acousticness, self.max_acousticness),
        ];
        for (k, lo, hi) in checks {
            if lo.is_none() && hi.is_none() {
                continue;
            }
            let Some(&v) = af.get(k) else {
                return false;
            };
            if let Some(min_v) = lo
                && v < min_v
            {
                return false;
            }
            if let Some(max_v) = hi
                && v > max_v
            {
                return false;
            }
        }
        true
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtistRef {
    pub id: String,
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackItem {
    pub track_id: String,
    pub isrc: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub work_id: Option<String>,
    pub title: String,
    pub artists: Vec<ArtistRef>,
    pub album_id: Option<String>,
    pub album_title: String,
    pub genres: Vec<String>,
    pub audio_features: Option<HashMap<String, f32>>,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AlbumItem {
    pub album_id: String,
    pub upc: Option<String>,
    pub title: String,
    pub artist: String,
    pub artist_ids: Vec<String>,
    pub album_type: Option<String>,
    pub total_tracks: Option<i64>,
    pub release_year: Option<i32>,
    pub label: Option<String>,
    pub cohesion: Option<f64>,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtistItem {
    pub artist_id: String,
    pub name: String,
    pub genres: Vec<String>,
    pub followers: Option<i64>,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResolvedSeedInfo {
    #[serde(rename = "type")]
    pub seed_type: String,
    pub value: String,
    pub weight: f32,
    pub basis: String,
    pub resolved_entity_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UnresolvedSeed {
    #[serde(rename = "type")]
    pub seed_type: String,
    pub value: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackRecommendationResponse {
    pub model_version: String,
    pub basis: String,
    pub resolved_seeds: Vec<ResolvedSeedInfo>,
    pub unresolved_seeds: Vec<UnresolvedSeed>,
    pub tracks: Vec<TrackItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AlbumRecommendationResponse {
    pub model_version: String,
    pub resolved_seeds: Vec<ResolvedSeedInfo>,
    pub unresolved_seeds: Vec<UnresolvedSeed>,
    pub albums: Vec<AlbumItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtistRecommendationResponse {
    pub model_version: String,
    pub resolved_seeds: Vec<ResolvedSeedInfo>,
    pub unresolved_seeds: Vec<UnresolvedSeed>,
    pub artists: Vec<ArtistItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GenreCount {
    pub genre: String,
    pub track_count: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResolveQuery {
    #[serde(rename = "type")]
    pub seed_type: String,
    pub value: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResolveResultItem {
    #[serde(rename = "type")]
    pub seed_type: String,
    pub value: String,
    pub resolved: bool,
    pub canonical_id: Option<String>,
    pub basis: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResolveResponse {
    pub model_version: String,
    pub results: Vec<ResolveResultItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BundleStats {
    pub model_version: String,
    pub storage_format: String,
    pub dim: usize,
    pub tracks: usize,
    pub albums: usize,
    pub studio_albums: usize,
    pub artists: usize,
    pub genres: usize,
    pub vibe_loaded: bool,
    pub acarec_loaded: bool,
}

#[derive(Debug, Clone)]
pub struct TrackRecommendOptions {
    pub limit: usize,
    pub max_per_artist: usize,
    pub artist_spacing: usize,
    pub max_per_album: usize,
    pub novelty: f32,
    pub diversity: f32,
    pub lse_temp: f32,
    pub neg_beta: f32,
    pub neg_tau: f32,
    pub exclude_track_ids: Vec<String>,
    pub audio_filters: Option<AudioFilters>,
}

impl Default for TrackRecommendOptions {
    fn default() -> Self {
        Self {
            limit: 20,
            max_per_artist: 2,
            artist_spacing: 2,
            max_per_album: 2,
            novelty: 0.0,
            diversity: 0.0,
            lse_temp: 3.0,
            neg_beta: 0.65,
            neg_tau: 0.12,
            exclude_track_ids: Vec::new(),
            audio_filters: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AlbumRecommendOptions {
    pub limit: usize,
    pub album_types: Option<Vec<String>>,
    pub min_tracks: i64,
    pub release_year_min: Option<i32>,
    pub release_year_max: Option<i32>,
    pub max_per_artist: usize,
    pub exclude_album_ids: Vec<String>,
    pub deduplicate_editions: bool,
    pub peer_scale: bool,
    pub exclude_seed_artists: bool,
    pub diversity: f32,
    pub lse_temp: f32,
}

impl Default for AlbumRecommendOptions {
    fn default() -> Self {
        Self {
            limit: 20,
            album_types: Some(vec!["album".to_string()]),
            min_tracks: 6,
            release_year_min: None,
            release_year_max: None,
            max_per_artist: 1,
            exclude_album_ids: Vec::new(),
            deduplicate_editions: true,
            peer_scale: true,
            exclude_seed_artists: false,
            diversity: 0.35,
            lse_temp: 3.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ArtistRecommendOptions {
    pub limit: usize,
    pub exclude_artist_ids: Vec<String>,
    pub min_followers: i64,
    pub peer_scale: bool,
    pub diversity: f32,
    pub lse_temp: f32,
}

impl Default for ArtistRecommendOptions {
    fn default() -> Self {
        Self {
            limit: 20,
            exclude_artist_ids: Vec::new(),
            min_followers: 0,
            peer_scale: true,
            diversity: 0.35,
            lse_temp: 3.0,
        }
    }
}
