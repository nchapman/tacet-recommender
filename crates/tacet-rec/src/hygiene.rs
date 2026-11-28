use regex::Regex;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::LazyLock;
use unicode_normalization::UnicodeNormalization;

/// NFKD diacritic-stripped lowercase key for international artist alias lookup.
pub fn fold_ascii(text: &str) -> String {
    text.nfkd()
        .filter(|c| c.is_ascii())
        .collect::<String>()
        .trim()
        .to_lowercase()
}

/// Normalize ISRC: uppercase, strip hyphens and spaces.
pub fn norm_isrc(val: &str) -> String {
    val.trim().to_uppercase().replace(['-', ' '], "")
}

#[derive(Debug, Default, Deserialize)]
struct ArtistGraphRaw {
    #[serde(default)]
    self_aliases: HashMap<String, Vec<String>>,
    #[serde(default)]
    related_projects: HashMap<String, Vec<String>>,
}

#[derive(Debug, Default)]
pub struct ArtistGraphRules {
    self_aliases: HashMap<String, HashSet<String>>,
    related_projects: HashMap<String, HashSet<String>>,
}

impl ArtistGraphRules {
    pub fn load(path: &Path) -> Self {
        let Ok(raw_str) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        let Ok(raw) = serde_json::from_str::<ArtistGraphRaw>(&raw_str) else {
            return Self::default();
        };
        Self {
            self_aliases: raw
                .self_aliases
                .into_iter()
                .map(|(k, v)| (k, v.into_iter().collect()))
                .collect(),
            related_projects: raw
                .related_projects
                .into_iter()
                .map(|(k, v)| (k, v.into_iter().collect()))
                .collect(),
        }
    }

    pub fn is_self_alias(&self, a: &str, b: &str) -> bool {
        if a == b {
            return true;
        }
        self.self_aliases.get(a).is_some_and(|s| s.contains(b))
    }

    pub fn is_related_project(&self, a: &str, b: &str) -> bool {
        self.related_projects.get(a).is_some_and(|s| s.contains(b))
    }

    pub fn same_family(&self, a: &str, b: &str) -> bool {
        self.is_self_alias(a, b) || self.is_related_project(a, b)
    }
}

static PAREN_EDITION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\s*[\(\[]([^)\]]*(?:deluxe|remaster|anniversary|edition|expanded|bonus|explicit|clean|version|reissue|special|super|collector|legacy|complete|disc\s*\d+|mono|stereo|live|acoustic|demo|session|radio\s*edit|single|mix|remix)[^)\]]*)[\)\]]").unwrap()
});
static DASH_EDITION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\s*[-–—:]\s*(?:deluxe|remaster(?:ed)?|anniversary|expanded|special|bonus|super\s*deluxe|reissue|complete|legacy|collector'?s?|mono|stereo|live|acoustic|demo|radio\s*edit|remix|edition).*$").unwrap()
});
static LIVE_VARIANT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:\b(?:live\s+(?:at|in|from|on|@|\d{4})|in\s+concert|unplugged|bbc\s+(?:session|radio)|peel\s+session|tiny\s+desk|kexp|audiotree|daytrotter|mtv\s+unplugged|bootleg)\b|[\(\[](?:live|acoustic\s+session|demo|rehearsal)[\)\]])").unwrap()
});
static COMPILATION_TITLE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:greatest\s+hits|best\s+of|the\s+very\s+best|anthology|essential\s+|complete\s+recordings|complete\s+studio|box\s+set|singles\s+collection|collection|definitive|gold\s+collection|ultimate\s+|hits\s+collection|retrospective|discography|b-?sides|rarities|outtakes|demos|early\s+years|live\s+at|live\s+in|in\s+concert)\b").unwrap()
});
static PLACEHOLDER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:various\s+artists?|unknown(?:\s+artist)?|\[unknown\]|untitled|n/a|none|test|karaoke|sound\s+effects?|white\s+noise|rain\s+sounds?|nature\s+sounds?|sleep\s+sounds?)$").unwrap()
});
static NON_MUSIC_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:asmr|white\s+noise|pink\s+noise|brown\s+noise|binaural\s+beats?|guided\s+meditation|sleep\s+aid|audiobook|podcast|comedy\s+special|stand-?up\s+comedy|spoken\s+word|karaoke\s+version|tribute\s+band|lullaby\s+renditions?|8-?bit\s+tribute|sped\s+up|slowed\s*\+?\s*reverb|nightcore)\b").unwrap()
});
static WORSHIP_GENRE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:worship|ccm|christian|gospel|praise|hymns?)\b").unwrap()
});
static RELIGIOUS_MOOD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:worship|christian|gospel|church|praise|hymn|spiritual|sacred|devotional|jesus|god|bible)\b").unwrap()
});
static DECADE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:(?:19|20)?([5-9]0|00|10|20))'?s\b").unwrap());

pub fn is_live_variant(title: &str) -> bool {
    LIVE_VARIANT_RE.is_match(title)
}

pub fn is_compilation_or_archival(title: &str) -> bool {
    COMPILATION_TITLE_RE.is_match(title)
}

pub fn is_placeholder_name(name: &str) -> bool {
    let t = name.trim();
    t.is_empty() || PLACEHOLDER_RE.is_match(t)
}

pub fn is_non_music_title(title: &str) -> bool {
    NON_MUSIC_RE.is_match(title)
}

pub fn has_worship_genres(genres: &[String]) -> bool {
    genres.iter().any(|g| WORSHIP_GENRE_RE.is_match(g))
}

pub fn is_religious_mood(mood_texts: &[String]) -> bool {
    mood_texts.iter().any(|t| RELIGIOUS_MOOD_RE.is_match(t))
}

pub fn normalize_title_stem(title: &str) -> (String, bool) {
    let s1 = PAREN_EDITION_RE.replace_all(title, "");
    let s2 = DASH_EDITION_RE.replace_all(&s1, "");
    let had_edition = s1.len() != title.len() || s2.len() != s1.len();
    let cleaned: String = s2
        .to_lowercase()
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c.is_whitespace() {
                c
            } else {
                ' '
            }
        })
        .collect();
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    (collapsed, had_edition)
}

pub fn clean_album_display_title(title: &str) -> String {
    let s1 = PAREN_EDITION_RE.replace_all(title, "");
    let s2 = DASH_EDITION_RE.replace_all(&s1, "");
    let trimmed = s2.trim();
    if trimmed.len() >= 2 {
        trimmed.to_string()
    } else {
        title.trim().to_string()
    }
}

pub fn parse_mood_decade_range(mood_texts: &[String]) -> Option<(i32, i32)> {
    let mut lo = i32::MAX;
    let mut hi = i32::MIN;
    for t in mood_texts {
        for cap in DECADE_RE.captures_iter(t) {
            if let Some(m) = cap.get(1)
                && let Ok(d) = m.as_str().parse::<i32>()
            {
                let yr = if d >= 50 { 1900 + d } else { 2000 + d };
                lo = lo.min(yr);
                hi = hi.max(yr + 9);
            }
        }
    }
    if lo <= hi { Some((lo, hi)) } else { None }
}

pub fn musicology_overlap(seed: &HashMap<String, f64>, cand: Option<&HashMap<String, f64>>) -> f32 {
    if seed.is_empty() {
        return 0.0;
    }
    let Some(cand) = cand else {
        return 0.0;
    };
    if cand.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (k, &va) in seed {
        na += va * va;
        if let Some(&vb) = cand.get(k) {
            dot += va * vb;
        }
    }
    for &vb in cand.values() {
        nb += vb * vb;
    }
    if na <= 1e-12 || nb <= 1e-12 {
        0.0
    } else {
        (dot / (na.sqrt() * nb.sqrt())) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_ascii_and_norm_isrc() {
        assert_eq!(fold_ascii("  Björk  "), "bjork");
        assert_eq!(fold_ascii("Café Tacvba"), "cafe tacvba");
        assert_eq!(norm_isrc(" us-rc1-76-07839 "), "USRC17607839");
    }

    #[test]
    fn title_stem_and_edition_cleaning() {
        let (stem, had_ed) = normalize_title_stem("Loveless (2012 Remaster)");
        assert_eq!(stem, "loveless");
        assert!(had_ed);

        let (stem2, had_ed2) = normalize_title_stem("Time - Live at Pompeii");
        assert_eq!(stem2, "time");
        assert!(had_ed2);

        let (stem3, had_ed3) = normalize_title_stem("Only Shallow");
        assert_eq!(stem3, "only shallow");
        assert!(!had_ed3);

        assert_eq!(
            clean_album_display_title("Souvlaki (Deluxe Edition)"),
            "Souvlaki"
        );
    }

    #[test]
    fn live_non_music_placeholder_and_worship_detectors() {
        assert!(is_live_variant("Paranoid Android (Live)"));
        assert!(is_live_variant("Tiny Desk Concert"));
        assert!(!is_live_variant("Live Forever"));

        assert!(is_non_music_title("8 Hour Brown Noise for Sleep"));
        assert!(is_non_music_title("Guided Meditation Vol. 1"));
        assert!(!is_non_music_title("Only Shallow"));

        assert!(is_placeholder_name("Various Artists"));
        assert!(is_placeholder_name("   "));
        assert!(!is_placeholder_name("Ichiko Aoba"));

        assert!(has_worship_genres(&["contemporary worship".into()]));
        assert!(!has_worship_genres(&[
            "shoegaze".into(),
            "dream pop".into()
        ]));

        assert!(is_religious_mood(&["sunday church gospel".into()]));
        assert!(!is_religious_mood(&["rainy tokyo jazz cafe".into()]));
    }

    #[test]
    fn mood_decade_range_parsing() {
        assert_eq!(
            parse_mood_decade_range(&["90s shoegaze".into()]),
            Some((1990, 1999))
        );
        assert_eq!(
            parse_mood_decade_range(&["late 70s and early 80's funk".into()]),
            Some((1970, 1989))
        );
        assert_eq!(
            parse_mood_decade_range(&["2000s indie sleaze".into()]),
            Some((2000, 2009))
        );
        assert_eq!(parse_mood_decade_range(&["warm analog dub".into()]), None);
    }

    #[test]
    fn artist_graph_and_musicology_overlap() {
        let dir = std::env::temp_dir().join(format!("tacet_hygiene_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("artist_graph.json");
        std::fs::write(
            &path,
            r#"{"self_aliases":{"a1":["a2"]},"related_projects":{"a1":["b1"]}}"#,
        )
        .unwrap();
        let rules = ArtistGraphRules::load(&path);
        assert!(rules.is_self_alias("a1", "a1"));
        assert!(rules.is_self_alias("a1", "a2"));
        assert!(!rules.is_self_alias("a1", "b1"));
        assert!(rules.is_related_project("a1", "b1"));
        assert!(rules.same_family("a1", "b1"));
        let _ = std::fs::remove_dir_all(&dir);

        let seed = HashMap::from([("prod:x".into(), 1.0), ("lbl:y".into(), 1.0)]);
        let cand = HashMap::from([("prod:x".into(), 1.0), ("lbl:z".into(), 1.0)]);
        let ov = musicology_overlap(&seed, Some(&cand));
        assert!((ov - 0.5).abs() < 1e-5, "expected 0.5 overlap, got {ov}");
    }
}
