use crate::error::Result;
use moka::sync::Cache;
use rusqlite::{Connection, OpenFlags, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct TrackMeta {
    pub track_id: String,
    pub title: String,
    pub artist_ids: Vec<String>,
    pub artist_names: Vec<String>,
    pub album_id: Option<String>,
    pub album_title: String,
    pub isrc: Option<String>,
    pub genres: Vec<String>,
    pub popularity: i64,
    pub audio_features: Option<HashMap<String, f32>>,
    pub work_id: Option<String>,
    pub acclaim: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AlbumMeta {
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub artist: String,
    #[serde(default)]
    pub artist_ids: Vec<String>,
    pub album_type: Option<String>,
    pub total_tracks: Option<i64>,
    pub release_year: Option<i32>,
    pub popularity: Option<i64>,
    pub label: Option<String>,
    pub upc: Option<String>,
    pub cohesion: Option<f64>,
    pub canonical_album_id: Option<String>,
    pub acclaim: Option<f64>,
    pub audio_profile: Option<Vec<f32>>,
    pub musicology: Option<HashMap<String, f64>>,
    #[serde(default)]
    pub genres: Vec<String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ArtistMeta {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub genres: Vec<String>,
    pub followers_total: Option<i64>,
    pub popularity: Option<i64>,
    pub primary_track_count: Option<i64>,
    pub acclaim: Option<f64>,
    pub musicology: Option<HashMap<String, f64>>,
}

thread_local! {
    static TL_CONNS: RefCell<HashMap<PathBuf, Connection>> = RefCell::new(HashMap::new());
}

/// Thread-safe, read-only SQLite metadata store with bounded LRU caches.
pub struct MetadataStore {
    db_path: PathBuf,
    mmap_bytes: u64,
    compact_caches: bool,
    track_cache: Cache<String, Option<Arc<TrackMeta>>>,
    album_cache: Cache<String, Option<Arc<AlbumMeta>>>,
    artist_cache: Cache<String, Option<Arc<ArtistMeta>>>,
}

impl MetadataStore {
    pub fn open(db_path: &Path) -> Result<Self> {
        Self::open_with_options(db_path, false)
    }

    pub fn open_with_options(db_path: &Path, low_memory: bool) -> Result<Self> {
        let mmap_bytes = if low_memory { 0 } else { 256 * 1024 * 1024 };
        Self::open_with_config(db_path, mmap_bytes, low_memory)
    }

    pub fn open_with_config(db_path: &Path, mmap_bytes: u64, compact_caches: bool) -> Result<Self> {
        let canonical = db_path
            .canonicalize()
            .unwrap_or_else(|_| db_path.to_path_buf());
        // Verify we can open and query the database immediately.
        let conn = open_readonly(&canonical, mmap_bytes, compact_caches)?;
        let _: i64 = conn.query_row("SELECT 1", [], |r| r.get(0))?;
        let (trk_cap, alb_cap, art_cap) = if compact_caches {
            (512, 256, 256)
        } else {
            (16_384, 16_384, 16_384)
        };
        Ok(Self {
            db_path: canonical,
            mmap_bytes,
            compact_caches,
            track_cache: Cache::new(trk_cap),
            album_cache: Cache::new(alb_cap),
            artist_cache: Cache::new(art_cap),
        })
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    /// Fast B-tree prefix scan on `artist_names` (used while the in-memory search index warms up
    /// or in `--low-memory` mode).
    pub fn search_artist_names_prefix(&self, folded_prefix: &str, limit: usize) -> Vec<String> {
        if folded_prefix.len() < 2 || limit == 0 {
            return Vec::new();
        }
        let mut upper = folded_prefix.to_string();
        if let Some(last) = upper.pop() {
            let next_ch = char::from_u32((last as u32) + 1).unwrap_or('\u{10FFFF}');
            upper.push(next_ch);
        } else {
            return Vec::new();
        }
        self.with_conn(|conn| {
            let mut stmt = conn.prepare_cached(
                "SELECT artist_id FROM artist_names WHERE name_key >= ?1 AND name_key < ?2 LIMIT ?3",
            )?;
            let mut rows = stmt.query(rusqlite::params![folded_prefix, upper, limit as i64])?;
            let mut out = Vec::new();
            while let Some(r) = rows.next()? {
                out.push(r.get::<_, String>(0)?);
            }
            Ok(out)
        })
        .unwrap_or_default()
    }

    fn with_conn<T>(&self, f: impl FnOnce(&Connection) -> rusqlite::Result<T>) -> Result<T> {
        let path = &self.db_path;
        let mmap_bytes = self.mmap_bytes;
        let compact = self.compact_caches;
        let res = TL_CONNS.with(|cell| {
            let mut map = cell.borrow_mut();
            if !map.contains_key(path) {
                let conn = open_readonly(path, mmap_bytes, compact)?;
                map.insert(path.clone(), conn);
            }
            let conn = map.get(path).expect("inserted");
            f(conn)
        })?;
        Ok(res)
    }

    pub fn get_track(&self, track_id: &str) -> Option<Arc<TrackMeta>> {
        if let Some(hit) = self.track_cache.get(track_id) {
            return hit;
        }
        let fetched = self
            .with_conn(|conn| {
                conn.query_row(
                    "SELECT track_id, title, artist_ids, artist_names, album_id, album_title, \
                     isrc, genres, popularity, audio_features, work_id, acclaim \
                     FROM tracks WHERE track_id = ?1",
                    [track_id],
                    |row| {
                        let artist_ids_j: Option<String> = row.get(2)?;
                        let artist_names_j: Option<String> = row.get(3)?;
                        let genres_j: Option<String> = row.get(7)?;
                        let af_j: Option<String> = row.get(9)?;
                        Ok(Arc::new(TrackMeta {
                            track_id: row.get(0)?,
                            title: row.get::<_, Option<String>>(1)?.unwrap_or_default(),
                            artist_ids: artist_ids_j
                                .and_then(|s| serde_json::from_str(&s).ok())
                                .unwrap_or_default(),
                            artist_names: artist_names_j
                                .and_then(|s| serde_json::from_str(&s).ok())
                                .unwrap_or_default(),
                            album_id: row.get(4)?,
                            album_title: row.get::<_, Option<String>>(5)?.unwrap_or_default(),
                            isrc: row.get(6)?,
                            genres: genres_j
                                .and_then(|s| serde_json::from_str(&s).ok())
                                .unwrap_or_default(),
                            popularity: row.get::<_, Option<i64>>(8)?.unwrap_or(0),
                            audio_features: af_j.and_then(|s| serde_json::from_str(&s).ok()),
                            work_id: row.get(10)?,
                            acclaim: row.get::<_, Option<f64>>(11)?.unwrap_or(0.0) as f32,
                        }))
                    },
                )
                .optional()
            })
            .ok()
            .flatten();
        self.track_cache
            .insert(track_id.to_string(), fetched.clone());
        fetched
    }

    pub fn get_album(&self, album_id: &str) -> Option<Arc<AlbumMeta>> {
        if let Some(hit) = self.album_cache.get(album_id) {
            return hit;
        }
        let fetched = self
            .with_conn(|conn| {
                let raw: Option<String> = conn
                    .query_row(
                        "SELECT meta_json FROM albums WHERE album_id = ?1",
                        [album_id],
                        |r| r.get(0),
                    )
                    .optional()?;
                Ok(raw.and_then(|s| serde_json::from_str::<AlbumMeta>(&s).ok().map(Arc::new)))
            })
            .ok()
            .flatten();
        self.album_cache
            .insert(album_id.to_string(), fetched.clone());
        fetched
    }

    pub fn get_artist(&self, artist_id: &str) -> Option<Arc<ArtistMeta>> {
        if let Some(hit) = self.artist_cache.get(artist_id) {
            return hit;
        }
        let fetched = self
            .with_conn(|conn| {
                let raw: Option<String> = conn
                    .query_row(
                        "SELECT meta_json FROM artists WHERE artist_id = ?1",
                        [artist_id],
                        |r| r.get(0),
                    )
                    .optional()?;
                Ok(raw.and_then(|s| serde_json::from_str::<ArtistMeta>(&s).ok().map(Arc::new)))
            })
            .ok()
            .flatten();
        self.artist_cache
            .insert(artist_id.to_string(), fetched.clone());
        fetched
    }

    pub fn resolve_alias(&self, ns: &str, external_id: &str) -> Option<String> {
        self.with_conn(|conn| {
            conn.query_row(
                "SELECT canonical_id FROM aliases WHERE ns = ?1 AND external_id = ?2",
                [ns, external_id],
                |r| r.get(0),
            )
            .optional()
        })
        .ok()
        .flatten()
    }

    pub fn resolve_artist_name(&self, key: &str) -> Option<String> {
        self.with_conn(|conn| {
            conn.query_row(
                "SELECT artist_id FROM artist_names WHERE name_key = ?1",
                [key],
                |r| r.get(0),
            )
            .optional()
        })
        .ok()
        .flatten()
    }

    pub fn get_artist_top_tracks(&self, artist_id: &str) -> Option<Vec<String>> {
        self.with_conn(|conn| {
            let raw: Option<String> = conn
                .query_row(
                    "SELECT tracks_json FROM artist_top_tracks WHERE artist_id = ?1",
                    [artist_id],
                    |r| r.get(0),
                )
                .optional()?;
            Ok(raw.and_then(|s| serde_json::from_str::<Vec<String>>(&s).ok()))
        })
        .ok()
        .flatten()
    }

    pub fn get_genre_counts(&self) -> HashMap<String, u64> {
        self.with_conn(|conn| {
            let raw: Option<String> = conn
                .query_row("SELECT v FROM kv WHERE k = 'genre_counts'", [], |r| {
                    r.get(0)
                })
                .optional()?;
            Ok(raw
                .and_then(|s| serde_json::from_str::<HashMap<String, u64>>(&s).ok())
                .unwrap_or_default())
        })
        .unwrap_or_default()
    }
}

fn open_readonly(
    path: &Path,
    mmap_bytes: u64,
    compact_caches: bool,
) -> rusqlite::Result<Connection> {
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    let cache_kb: i64 = if compact_caches { -1024 } else { -32768 };
    conn.execute_batch(&format!(
        "PRAGMA query_only = ON; PRAGMA mmap_size = {mmap_bytes}; PRAGMA cache_size = {cache_kb};"
    ))?;
    Ok(conn)
}
