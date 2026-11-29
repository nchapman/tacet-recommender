use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightedSeed {
    pub value: String,
    #[serde(default = "default_weight")]
    pub weight: f32,
}

fn default_weight() -> f32 {
    1.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeedType {
    Recording,
    ReleaseGroup,
    Artist,
    Genre,
    Mood,
    ColdRecording,
    ProfileCenter,
}

impl SeedType {
    pub fn as_str(self) -> &'static str {
        match self {
            SeedType::Recording => "recording",
            SeedType::ReleaseGroup => "release_group",
            SeedType::Artist => "artist",
            SeedType::Genre => "genre",
            SeedType::Mood => "mood",
            SeedType::ColdRecording => "cold_recording",
            SeedType::ProfileCenter => "profile_center",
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
pub struct ColdRecordingSeed {
    pub artist_mbid: Option<String>,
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
            ("min_tempo", self.min_tempo, "max_tempo", self.max_tempo),
            ("min_energy", self.min_energy, "max_energy", self.max_energy),
            (
                "min_danceability",
                self.min_danceability,
                "max_danceability",
                self.max_danceability,
            ),
            (
                "min_valence",
                self.min_valence,
                "max_valence",
                self.max_valence,
            ),
            (
                "min_acousticness",
                self.min_acousticness,
                "max_acousticness",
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
pub struct ArtistRef {
    pub artist_mbid: String,
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordingItem {
    pub recording_mbid: String,
    pub isrc: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub work_mbid: Option<String>,
    pub title: String,
    pub artists: Vec<ArtistRef>,
    pub release_group_mbid: Option<String>,
    pub release_group_title: String,
    pub genres: Vec<String>,
    pub audio_features: Option<HashMap<String, f32>>,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleaseGroupItem {
    pub release_group_mbid: String,
    pub upc: Option<String>,
    pub title: String,
    pub artist: String,
    pub artist_mbids: Vec<String>,
    pub primary_type: Option<String>,
    pub total_tracks: Option<i64>,
    pub release_year: Option<i32>,
    pub label: Option<String>,
    pub cohesion: Option<f64>,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtistItem {
    pub artist_mbid: String,
    pub name: String,
    pub genres: Vec<String>,
    pub followers: Option<i64>,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedSeedInfo {
    #[serde(rename = "type")]
    pub seed_type: String,
    pub value: String,
    pub weight: f32,
    pub basis: String,
    pub resolved_mbid: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnresolvedSeed {
    #[serde(rename = "type")]
    pub seed_type: String,
    pub value: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordingRecommendationResponse {
    pub model_version: String,
    pub basis: String,
    pub resolved_seeds: Vec<ResolvedSeedInfo>,
    pub unresolved_seeds: Vec<UnresolvedSeed>,
    pub recordings: Vec<RecordingItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleaseGroupRecommendationResponse {
    pub model_version: String,
    pub resolved_seeds: Vec<ResolvedSeedInfo>,
    pub unresolved_seeds: Vec<UnresolvedSeed>,
    pub release_groups: Vec<ReleaseGroupItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtistRecommendationResponse {
    pub model_version: String,
    pub resolved_seeds: Vec<ResolvedSeedInfo>,
    pub unresolved_seeds: Vec<UnresolvedSeed>,
    pub artists: Vec<ArtistItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenreCount {
    pub genre: String,
    pub recording_count: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolveQuery {
    #[serde(rename = "type")]
    pub seed_type: String,
    pub value: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolveResultItem {
    #[serde(rename = "type")]
    pub seed_type: String,
    pub value: String,
    pub resolved: bool,
    pub canonical_mbid: Option<String>,
    pub basis: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolveResponse {
    pub model_version: String,
    pub results: Vec<ResolveResultItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BundleStats {
    pub model_version: String,
    pub storage_format: String,
    pub dim: usize,
    pub recordings: usize,
    pub release_groups: usize,
    pub studio_release_groups: usize,
    pub artists: usize,
    pub genres: usize,
    pub vibe_loaded: bool,
    pub acarec_loaded: bool,
}

#[derive(Debug, Clone)]
pub struct RecordingRecommendOptions {
    pub limit: usize,
    pub max_per_artist: usize,
    pub artist_spacing: usize,
    pub max_per_release_group: usize,
    pub novelty: f32,
    pub diversity: f32,
    pub lse_temp: f32,
    pub neg_beta: f32,
    pub neg_tau: f32,
    pub exclude_recording_mbids: Vec<String>,
    pub audio_filters: Option<AudioFilters>,
    pub profile: Option<TasteProfile>,
    pub personalization: f32,
}

impl Default for RecordingRecommendOptions {
    fn default() -> Self {
        Self {
            limit: 20,
            max_per_artist: 2,
            artist_spacing: 2,
            max_per_release_group: 2,
            novelty: 0.0,
            diversity: 0.0,
            lse_temp: 3.0,
            neg_beta: 0.65,
            neg_tau: 0.12,
            exclude_recording_mbids: Vec::new(),
            audio_filters: None,
            profile: None,
            personalization: 0.25,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ReleaseGroupRecommendOptions {
    pub limit: usize,
    pub primary_types: Option<Vec<String>>,
    pub min_tracks: i64,
    pub release_year_min: Option<i32>,
    pub release_year_max: Option<i32>,
    pub max_per_artist: usize,
    pub exclude_release_group_mbids: Vec<String>,
    pub deduplicate_editions: bool,
    pub peer_scale: bool,
    pub exclude_seed_artists: bool,
    pub diversity: f32,
    pub lse_temp: f32,
    pub profile: Option<TasteProfile>,
    pub personalization: f32,
}

impl Default for ReleaseGroupRecommendOptions {
    fn default() -> Self {
        Self {
            limit: 20,
            primary_types: Some(vec!["album".to_string()]),
            min_tracks: 6,
            release_year_min: None,
            release_year_max: None,
            max_per_artist: 1,
            exclude_release_group_mbids: Vec::new(),
            deduplicate_editions: true,
            peer_scale: true,
            exclude_seed_artists: false,
            diversity: 0.35,
            lse_temp: 3.0,
            profile: None,
            personalization: 0.25,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ArtistRecommendOptions {
    pub limit: usize,
    pub exclude_artist_mbids: Vec<String>,
    pub min_followers: i64,
    pub peer_scale: bool,
    pub diversity: f32,
    pub lse_temp: f32,
    pub profile: Option<TasteProfile>,
    pub personalization: f32,
}

impl Default for ArtistRecommendOptions {
    fn default() -> Self {
        Self {
            limit: 20,
            exclude_artist_mbids: Vec::new(),
            min_followers: 0,
            peer_scale: true,
            diversity: 0.35,
            lse_temp: 3.0,
            profile: None,
            personalization: 0.25,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RerankOptions {
    pub limit: Option<usize>,
    pub diversity: f32,
    pub novelty: f32,
    pub max_per_artist: usize,
    pub lse_temp: f32,
    pub neg_beta: f32,
    pub neg_tau: f32,
    pub audio_filters: Option<AudioFilters>,
    pub profile: Option<TasteProfile>,
    pub personalization: f32,
}

impl Default for RerankOptions {
    fn default() -> Self {
        Self {
            limit: None,
            diversity: 0.0,
            novelty: 0.0,
            max_per_artist: 0,
            lse_temp: 3.0,
            neg_beta: 0.65,
            neg_tau: 0.12,
            audio_filters: None,
            profile: None,
            personalization: 0.25,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileCenter {
    pub weight: f32,
    pub vector: Vec<f32>,
    #[serde(default)]
    pub top_genres: Vec<String>,
    #[serde(default)]
    pub item_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TasteProfile {
    pub model_version: String,
    pub dim: usize,
    pub centers: Vec<ProfileCenter>,
    #[serde(default)]
    pub item_count: usize,
}

#[derive(Debug, Clone)]
pub struct BuildProfileOptions {
    pub k: Option<usize>,
    pub max_clusters: usize,
}

impl Default for BuildProfileOptions {
    fn default() -> Self {
        Self {
            k: None,
            max_clusters: 8,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildProfileResponse {
    pub profile: TasteProfile,
    pub resolved_count: usize,
    pub unresolved_count: usize,
    pub unresolved_items: Vec<UnresolvedSeed>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankRecordingsResponse {
    pub model_version: String,
    pub basis: String,
    pub resolved_seeds: Vec<ResolvedSeedInfo>,
    pub unresolved_seeds: Vec<UnresolvedSeed>,
    pub unresolved_candidates: Vec<String>,
    pub recordings: Vec<RecordingItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankReleaseGroupsResponse {
    pub model_version: String,
    pub resolved_seeds: Vec<ResolvedSeedInfo>,
    pub unresolved_seeds: Vec<UnresolvedSeed>,
    pub unresolved_candidates: Vec<String>,
    pub release_groups: Vec<ReleaseGroupItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankArtistsResponse {
    pub model_version: String,
    pub resolved_seeds: Vec<ResolvedSeedInfo>,
    pub unresolved_seeds: Vec<UnresolvedSeed>,
    pub unresolved_candidates: Vec<String>,
    pub artists: Vec<ArtistItem>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchEntityType {
    Artist,
    ReleaseGroup,
    Recording,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SearchItem {
    Artist {
        artist_mbid: String,
        name: String,
        genres: Vec<String>,
        popularity: i64,
    },
    ReleaseGroup {
        release_group_mbid: String,
        title: String,
        artist: String,
        release_year: Option<i32>,
        primary_type: Option<String>,
        popularity: i64,
    },
    Recording {
        recording_mbid: String,
        title: String,
        artists: Vec<String>,
        release_group_title: String,
        popularity: i64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResponse {
    #[serde(rename = "type")]
    pub entity_type: SearchEntityType,
    pub query: String,
    pub indexing: bool,
    pub items: Vec<SearchItem>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_filters_matches_ranges_and_missing_features() {
        let empty = AudioFilters::default();
        assert!(!empty.is_active());
        assert!(empty.matches(None));

        let filter = AudioFilters {
            min_tempo: Some(100.0),
            max_tempo: Some(130.0),
            min_energy: Some(0.5),
            ..Default::default()
        };
        assert!(filter.is_active());
        assert!(!filter.matches(None));

        let ok = HashMap::from([("tempo".into(), 120.0), ("energy".into(), 0.7)]);
        assert!(filter.matches(Some(&ok)));

        let too_slow = HashMap::from([("tempo".into(), 80.0), ("energy".into(), 0.7)]);
        assert!(!filter.matches(Some(&too_slow)));

        let missing_energy = HashMap::from([("tempo".into(), 120.0)]);
        assert!(!filter.matches(Some(&missing_energy)));
    }

    #[test]
    fn wire_types_serialize_canonical_snake_case() {
        let item = RecordingItem {
            recording_mbid: "00000000-0000-0000-0000-000000000001".into(),
            isrc: Some("USRC17607839".into()),
            work_mbid: Some("00000000-0000-0000-0000-000000000002".into()),
            title: "Test".into(),
            artists: vec![ArtistRef {
                artist_mbid: "00000000-0000-0000-0000-000000000003".into(),
                name: "Artist".into(),
            }],
            release_group_mbid: Some("00000000-0000-0000-0000-000000000004".into()),
            release_group_title: "Album".into(),
            genres: vec!["shoegaze".into()],
            audio_features: None,
            score: 0.9,
        };
        let v = serde_json::to_value(&item).unwrap();
        let obj = v.as_object().unwrap();
        assert!(obj.contains_key("recording_mbid"));
        assert!(obj.contains_key("release_group_mbid"));
        assert!(obj.contains_key("work_mbid"));
        assert!(obj.contains_key("isrc"));
        for k in obj.keys() {
            assert_eq!(k, &k.to_lowercase(), "unexpected camelCase key: {k}");
        }
    }
}
