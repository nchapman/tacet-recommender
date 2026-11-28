//! Compact in-memory catalog search index for artist, release group, and recording autocomplete.
//!
//! Built asynchronously in a background thread from the read-only `metadata.sqlite` so server
//! startup stays sub-second and zero bundle format changes are required.

use crate::error::Result;
use crate::hygiene::fold_ascii;
use crate::ids::EntityIdTable;
use rusqlite::{Connection, OpenFlags};
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Copy)]
struct SearchEntry {
    /// Index into the engine's corresponding `UuidTable` (tracks / albums / artists).
    id_idx: u32,
    /// Byte offset into `EntityIndex::arena`.
    key_off: u32,
    /// Total byte length of the folded searchable key in `arena`.
    key_len: u16,
    /// Byte length of the primary title/name prefix within the key (for exact/prefix boosts).
    title_len: u16,
    /// Popularity score clamped to 0..=100 (used for tie-breaking and sorting).
    pop: u8,
}

#[derive(Debug, Default)]
struct EntityIndex {
    arena: Vec<u8>,
    entries: Vec<SearchEntry>,
}

impl EntityIndex {
    fn push(&mut self, id_idx: u32, title_folded: &str, extra_folded: Option<&str>, pop: u8) {
        let title_bytes = title_folded.as_bytes();
        if title_bytes.is_empty() {
            return;
        }
        let Ok(key_off) = u32::try_from(self.arena.len()) else {
            return;
        };
        let title_len_clamped = title_bytes.len().min(200);
        self.arena.extend_from_slice(&title_bytes[..title_len_clamped]);
        if let Some(extra) = extra_folded {
            let eb = extra.as_bytes();
            if !eb.is_empty() {
                let extra_clamped = eb.len().min(160);
                self.arena.push(b' ');
                self.arena.extend_from_slice(&eb[..extra_clamped]);
            }
        }
        let total_len = self.arena.len() - key_off as usize;
        if let (Ok(key_len), Ok(title_len)) =
            (u16::try_from(total_len), u16::try_from(title_len_clamped))
        {
            self.entries.push(SearchEntry {
                id_idx,
                key_off,
                key_len,
                title_len,
                pop,
            });
        }
    }

    fn finalize(&mut self) {
        self.entries.sort_unstable_by_key(|a| std::cmp::Reverse(a.pop));
        self.arena.shrink_to_fit();
        self.entries.shrink_to_fit();
    }

    fn search(&self, query: &str, limit: usize) -> Vec<u32> {
        let folded = fold_ascii(query);
        let q = folded.trim();
        if q.len() < 2 || limit == 0 {
            return Vec::new();
        }
        let tokens: Vec<&[u8]> = q
            .split_whitespace()
            .filter(|t| !t.is_empty())
            .map(str::as_bytes)
            .collect();
        if tokens.is_empty() {
            return Vec::new();
        }
        let q_bytes = q.as_bytes();
        let first_tok = tokens[0];

        // Maintain a small sorted top-K buffer of (score, pop, id_idx).
        let mut best: Vec<(i32, u8, u32)> = Vec::with_capacity(limit + 1);
        let mut min_score = i32::MIN;

        for e in &self.entries {
            let start = e.key_off as usize;
            let hay = &self.arena[start..start + e.key_len as usize];

            // Fast reject on first token before checking remaining tokens.
            let Some(first_pos) = find_subslice(hay, first_tok) else {
                continue;
            };
            if tokens.len() > 1 && !tokens[1..].iter().all(|t| find_subslice(hay, t).is_some()) {
                continue;
            }

            let title = &hay[..e.title_len as usize];
            let mut score = (e.pop as i32) * 3;
            if title == q_bytes {
                score += 1200;
            } else if title.starts_with(q_bytes) {
                score += 700;
            } else if hay.starts_with(q_bytes) {
                score += 450;
            } else if first_pos < title.len() && (first_pos == 0 || hay[first_pos - 1] == b' ') {
                score += 320;
            } else if first_pos == 0 || hay[first_pos - 1] == b' ' {
                score += 160;
            }

            // Slight preference for tighter/shorter titles on equal prefix matches.
            score -= (title.len() as i32).min(80) / 4;

            if best.len() < limit || score > min_score {
                best.push((score, e.pop, e.id_idx));
                if best.len() > limit * 2 {
                    best.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
                    best.truncate(limit);
                    min_score = best.last().map(|x| x.0).unwrap_or(i32::MIN);
                }
            }
        }

        best.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        best.truncate(limit);
        best.into_iter().map(|(_, _, idx)| idx).collect()
    }
}

#[inline]
fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let nlen = needle.len();
    if nlen == 0 {
        return Some(0);
    }
    if nlen > haystack.len() {
        return None;
    }
    let first = needle[0];
    let mut i = 0usize;
    let end = haystack.len() - nlen;
    while i <= end {
        let rel = haystack[i..=end].iter().position(|&b| b == first)?;
        let pos = i + rel;
        if &haystack[pos..pos + nlen] == needle {
            return Some(pos);
        }
        i = pos + 1;
    }
    None
}

/// Complete in-memory search index for all three catalog entity types.
pub struct SearchIndex {
    artists: EntityIndex,
    release_groups: EntityIndex,
    recordings: EntityIndex,
}

impl SearchIndex {
    pub fn build(
        db_path: &Path,
        track_ids: &EntityIdTable,
        album_ids: &EntityIdTable,
        artist_ids: &EntityIdTable,
    ) -> Result<Self> {
        let conn = Connection::open_with_flags(
            db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.execute_batch("PRAGMA query_only = ON; PRAGMA cache_size = -16384;")?;

        // 1) Artists
        let mut artists = EntityIndex::default();
        {
            let mut stmt = conn.prepare(
                "SELECT artist_id, json_extract(meta_json, '$.name'), \
                 COALESCE(json_extract(meta_json, '$.popularity'), 0) FROM artists",
            )?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                let Some(idx) = artist_ids.get_index(&id) else {
                    continue;
                };
                let name: Option<String> = row.get(1)?;
                let Some(name) = name else { continue };
                let pop: i64 = row.get::<_, Option<i64>>(2)?.unwrap_or(0);
                let folded = fold_ascii(&name);
                artists.push(idx as u32, &folded, None, pop.clamp(0, 100) as u8);
            }
        }
        artists.finalize();

        // 2) Release groups (albums)
        let mut release_groups = EntityIndex::default();
        {
            let mut stmt = conn.prepare(
                "SELECT album_id, json_extract(meta_json, '$.title'), \
                 json_extract(meta_json, '$.artist'), \
                 COALESCE(json_extract(meta_json, '$.popularity'), 0) FROM albums",
            )?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                let Some(idx) = album_ids.get_index(&id) else {
                    continue;
                };
                let title: Option<String> = row.get(1)?;
                let Some(title) = title else { continue };
                let artist: Option<String> = row.get(2)?;
                let pop: i64 = row.get::<_, Option<i64>>(3)?.unwrap_or(0);
                let tf = fold_ascii(&title);
                let af = artist.as_deref().map(fold_ascii);
                release_groups.push(idx as u32, &tf, af.as_deref(), pop.clamp(0, 100) as u8);
            }
        }
        release_groups.finalize();

        // 3) Recordings (tracks) — deduplicate identical (folded_title, folded_primary_artist)
        // keeping the highest-popularity recording so autocomplete stays crisp.
        let mut recordings = EntityIndex::default();
        {
            let mut stmt = conn.prepare(
                "SELECT track_id, title, artist_names, COALESCE(popularity, 0) FROM tracks",
            )?;
            let mut rows = stmt.query([])?;
            let mut seen_best: HashMap<(String, String), (u32, u8)> = HashMap::new();
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                let Some(idx) = track_ids.get_index(&id) else {
                    continue;
                };
                let title: Option<String> = row.get(1)?;
                let Some(title) = title else { continue };
                let artist_json: Option<String> = row.get(2)?;
                let primary_artist = artist_json
                    .as_deref()
                    .and_then(|s| serde_json::from_str::<Vec<String>>(s).ok())
                    .and_then(|mut v| if v.is_empty() { None } else { Some(v.swap_remove(0)) })
                    .unwrap_or_default();
                let pop = row.get::<_, Option<i64>>(3)?.unwrap_or(0).clamp(0, 100) as u8;
                let tf = fold_ascii(&title);
                if tf.is_empty() {
                    continue;
                }
                let af = fold_ascii(&primary_artist);
                let key = (tf, af);
                match seen_best.get_mut(&key) {
                    Some(prev) => {
                        if pop > prev.1 {
                            *prev = (idx as u32, pop);
                        }
                    }
                    None => {
                        seen_best.insert(key, (idx as u32, pop));
                    }
                }
            }
            for ((tf, af), (idx, pop)) in seen_best {
                let extra = if af.is_empty() { None } else { Some(af.as_str()) };
                recordings.push(idx, &tf, extra, pop);
            }
        }
        recordings.finalize();

        Ok(Self {
            artists,
            release_groups,
            recordings,
        })
    }

    pub fn search_artists(&self, query: &str, limit: usize) -> Vec<u32> {
        self.artists.search(query, limit)
    }

    pub fn search_release_groups(&self, query: &str, limit: usize) -> Vec<u32> {
        self.release_groups.search(query, limit)
    }

    pub fn search_recordings(&self, query: &str, limit: usize) -> Vec<u32> {
        self.recordings.search(query, limit)
    }

    pub fn stats(&self) -> (usize, usize, usize) {
        (
            self.artists.entries.len(),
            self.release_groups.entries.len(),
            self.recordings.entries.len(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entity_index_ranks_exact_and_prefix_and_multi_token_matches() {
        let mut idx = EntityIndex::default();
        idx.push(0, "loveless", Some("my bloody valentine"), 78);
        idx.push(1, "loveless nights", Some("some cover band"), 40);
        idx.push(2, "souvlaki", Some("slowdive"), 76);
        idx.push(3, "when you sleep", Some("my bloody valentine"), 75);
        idx.finalize();

        // Exact title beats prefix
        let res = idx.search("Loveless", 5);
        assert_eq!(res[0], 0);
        assert_eq!(res[1], 1);

        // Multi-token across title + artist
        let res = idx.search("sleep valentine", 5);
        assert_eq!(res, vec![3]);

        // Single-char query returns empty
        assert!(idx.search("l", 5).is_empty());
    }
}
