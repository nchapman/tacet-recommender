use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use tacet_rec::{
    ArtistRecommendOptions, ColdRecordingSeed, RecommenderEngine, RecordingRecommendOptions,
    ReleaseGroupRecommendOptions, SeedSpec, SeedType,
};

#[derive(Deserialize)]
struct GoldenFixture {
    ids: HashMap<String, String>,
    math: GoldenMath,
    vibe: GoldenVibe,
    acarec: GoldenAcaRec,
    queries: GoldenQueries,
}

#[derive(Deserialize)]
struct GoldenMath {
    track_emb_0_first16: Vec<f32>,
    track_emb_0_dot_subset: Vec<f32>,
}

#[derive(Deserialize)]
struct GoldenVibe {
    rainy_day_tokyo_jazz_cafe_first16: Vec<f32>,
    warm_cooking_dinner_groove_first16: Vec<f32>,
}

#[derive(Deserialize)]
struct GoldenAcaRec {
    radiohead_acoustic_first16: Vec<f32>,
}

#[derive(Deserialize)]
struct GoldenQueries {
    similar_artists_fishmans: Vec<String>,
    similar_albums_alb0: Vec<String>,
    similar_tracks_trk0: Vec<String>,
    vibe_tokyo_jazz: Vec<String>,
    khr_plus_groove: Vec<String>,
    rh_minus_khr: Vec<String>,
}

fn lite_bundle_path() -> Option<PathBuf> {
    let env_dir = std::env::var("TACET_V8_2_LITE_DIR").ok()?;
    let p = PathBuf::from(env_dir);
    let m = if p.join("model").exists() {
        p.join("model")
    } else {
        p
    };
    if m.join("metadata.sqlite").exists() {
        Some(m)
    } else {
        None
    }
}

#[test]
fn golden_parity_v8_2_lite() {
    let Some(bundle_path) = lite_bundle_path() else {
        eprintln!("Skipping golden_parity_v8_2_lite: local v8_2_lite bundle not present");
        return;
    };
    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/golden_v8_2_lite.json");
    let fixture: GoldenFixture =
        serde_json::from_str(&std::fs::read_to_string(&fixture_path).expect("fixture")).unwrap();

    let eng = RecommenderEngine::load(&bundle_path).expect("load v8_2_lite");
    eprintln!("Loaded stats: {:?}", eng.stats());
    // Bundle may be v8.2-lite or v8.3-lite (same embeddings/mix; v8.3 drops audio columns).
    assert!(
        eng.model_version.ends_with("-lite"),
        "expected a lite bundle, got {}",
        eng.model_version
    );

    // 1. Exact NF4 embedding & dot_subset parity
    let v0 = eng.track_embedding(0);
    for (i, (&got, &want)) in v0
        .iter()
        .take(16)
        .zip(fixture.math.track_emb_0_first16.iter())
        .enumerate()
    {
        assert!(
            (got - want).abs() < 1e-4,
            "track_emb[0][{i}] mismatch: got={got} want={want}"
        );
    }
    let dots = eng.track_dot_subset(&[0, 1, 2, 10, 100, 1234], &v0);
    for (i, (&got, &want)) in dots
        .iter()
        .zip(fixture.math.track_emb_0_dot_subset.iter())
        .enumerate()
    {
        assert!(
            (got - want).abs() < 1e-4,
            "dot_subset[{i}] mismatch: got={got} want={want}"
        );
    }

    // 2. Exact ONNX Vibe parity
    let vibe_tokyo = eng.encode_vibe("rainy day tokyo jazz cafe").expect("vibe");
    for (i, (&got, &want)) in vibe_tokyo
        .iter()
        .take(16)
        .zip(fixture.vibe.rainy_day_tokyo_jazz_cafe_first16.iter())
        .enumerate()
    {
        assert!(
            (got - want).abs() < 1e-2,
            "vibe tokyo[{i}] mismatch: got={got} want={want}"
        );
    }
    let vibe_groove = eng
        .encode_vibe("warm cooking dinner groove")
        .expect("vibe groove");
    for (i, (&got, &want)) in vibe_groove
        .iter()
        .take(16)
        .zip(fixture.vibe.warm_cooking_dinner_groove_first16.iter())
        .enumerate()
    {
        assert!(
            (got - want).abs() < 1e-2,
            "vibe groove[{i}] mismatch: got={got} want={want}"
        );
    }

    // 3. Exact ONNX ACARec parity (metadata-only content; audio features removed in v8.3)
    let rh = &fixture.ids["radiohead"];
    let ac = eng
        .predict_cold_recording(&ColdRecordingSeed {
            artist_mbid: Some(rh.clone()),
            artist_name: None,
            title: Some("Acoustic Test Ballad (Acoustic)".to_string()),
            genres: vec!["art rock".to_string(), "alternative rock".to_string()],
            duration_ms: Some(240_000.0),
            release_year: None,
            explicit: Some(false),
            weight: 1.0,
        })
        .expect("acarec")
        .expect("acarec some");
    assert_eq!(ac.1, "artist_catalog_attention");
    for (i, (&got, &want)) in
        ac.0.iter()
            .take(16)
            .zip(fixture.acarec.radiohead_acoustic_first16.iter())
            .enumerate()
    {
        assert!(
            (got - want).abs() < 1e-3,
            "acarec[{i}] mismatch: got={got} want={want}"
        );
    }

    // 4. End-to-end recommendation parity checks
    let fish = &fixture.ids["fishmans"];
    let khr = &fixture.ids["khruangbin"];
    let trk0 = &fixture.ids["trk0"];
    let alb0 = &fixture.ids["alb0"];
    assert_eq!(
        eng.resolve_artist_id("Fishmans").as_deref(),
        Some(fish.as_str())
    );

    let overlap = |a: &[String], b: &[String]| -> usize {
        let sa: HashSet<&str> = a.iter().map(String::as_str).collect();
        let sb: HashSet<&str> = b.iter().map(String::as_str).collect();
        sa.intersection(&sb).count()
    };

    let sim_art: Vec<String> = eng
        .similar_artists(
            fish,
            &ArtistRecommendOptions {
                limit: 10,
                ..Default::default()
            },
        )
        .unwrap()
        .artists
        .into_iter()
        .map(|a| a.artist_mbid)
        .collect();
    let art_ov = overlap(&sim_art, &fixture.queries.similar_artists_fishmans);
    assert!(art_ov >= 7, "similar_artists overlap too low: {art_ov}/10");

    let sim_alb: Vec<String> = eng
        .similar_release_groups(
            alb0,
            &ReleaseGroupRecommendOptions {
                limit: 10,
                exclude_seed_artists: true,
                ..Default::default()
            },
        )
        .unwrap()
        .release_groups
        .into_iter()
        .map(|a| a.release_group_mbid)
        .collect();
    let alb_ov = overlap(&sim_alb, &fixture.queries.similar_albums_alb0);
    assert!(
        alb_ov >= 7,
        "similar_release_groups overlap too low: {alb_ov}/10"
    );

    let sim_trk: Vec<String> = eng
        .similar_recordings(
            trk0,
            &RecordingRecommendOptions {
                limit: 10,
                ..Default::default()
            },
        )
        .unwrap()
        .recordings
        .into_iter()
        .map(|t| t.recording_mbid)
        .collect();
    let trk_ov = overlap(&sim_trk, &fixture.queries.similar_tracks_trk0);
    assert!(
        trk_ov >= 8,
        "similar_recordings overlap too low: {trk_ov}/10"
    );

    let vibe_res: Vec<String> = eng
        .recommend_recordings(
            &[SeedSpec {
                entity_type: SeedType::Mood,
                value: "rainy day tokyo jazz cafe".to_string(),
                weight: 1.0,
            }],
            &[],
            &RecordingRecommendOptions {
                limit: 10,
                ..Default::default()
            },
        )
        .unwrap()
        .recordings
        .into_iter()
        .map(|t| t.recording_mbid)
        .collect();
    let vibe_ov = overlap(&vibe_res, &fixture.queries.vibe_tokyo_jazz);
    assert!(
        vibe_ov >= 8,
        "vibe_tokyo_jazz overlap too low: {vibe_ov}/10"
    );

    let mix_res: Vec<String> = eng
        .recommend_recordings(
            &[
                SeedSpec {
                    entity_type: SeedType::Artist,
                    value: khr.clone(),
                    weight: 1.0,
                },
                SeedSpec {
                    entity_type: SeedType::Mood,
                    value: "warm cooking dinner groove".to_string(),
                    weight: 1.0,
                },
            ],
            &[],
            &RecordingRecommendOptions {
                limit: 10,
                ..Default::default()
            },
        )
        .unwrap()
        .recordings
        .into_iter()
        .map(|t| t.recording_mbid)
        .collect();
    let mix_ov = overlap(&mix_res, &fixture.queries.khr_plus_groove);
    assert!(mix_ov >= 7, "khr_plus_groove overlap too low: {mix_ov}/10");

    let neg_res: Vec<String> = eng
        .recommend_recordings(
            &[
                SeedSpec {
                    entity_type: SeedType::Artist,
                    value: rh.clone(),
                    weight: 1.0,
                },
                SeedSpec {
                    entity_type: SeedType::Artist,
                    value: khr.clone(),
                    weight: -2.0,
                },
            ],
            &[],
            &RecordingRecommendOptions {
                limit: 10,
                ..Default::default()
            },
        )
        .unwrap()
        .recordings
        .into_iter()
        .map(|t| t.recording_mbid)
        .collect();
    let neg_ov = overlap(&neg_res, &fixture.queries.rh_minus_khr);
    assert!(neg_ov >= 7, "rh_minus_khr overlap too low: {neg_ov}/10");
}

/// Exact-parity pins for the entity tables 0.8.4 actually changed (album & artist
/// folding basis, `freq_exp=0.5`). Mirrors the track pins in `golden_parity_v8_2_lite`.
#[test]
fn golden_parity_album_artist_math_v0_8_4() {
    let Some(bundle_path) = lite_bundle_path() else {
        eprintln!("Skipping golden_parity_album_artist_math_v0_8_4: local lite bundle not present");
        return;
    };
    #[derive(Deserialize)]
    struct EntityMath {
        album_emb_0_first16: Vec<f32>,
        album_emb_0_dot_subset: Vec<f32>,
        artist_emb_0_first16: Vec<f32>,
        artist_emb_0_dot_subset: Vec<f32>,
    }
    #[derive(Deserialize)]
    struct Fixture {
        entity_math: EntityMath,
    }
    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/golden_v8_2_lite.json");
    let fixture: Fixture =
        serde_json::from_str(&std::fs::read_to_string(&fixture_path).expect("fixture")).unwrap();
    let eng = RecommenderEngine::load(&bundle_path).expect("load lite");
    assert_eq!(eng.model_version, "0.8.4-lite", "expected the 0.8.4-lite bundle");

    let subset = [0usize, 1, 2, 10, 100, 1234];
    for (name, v0, want16, dots, want_dots) in [
        ("album", eng.album_embedding(0), &fixture.entity_math.album_emb_0_first16,
         eng.album_dot_subset(&subset, &eng.album_embedding(0)), &fixture.entity_math.album_emb_0_dot_subset),
        ("artist", eng.artist_embedding(0), &fixture.entity_math.artist_emb_0_first16,
         eng.artist_dot_subset(&subset, &eng.artist_embedding(0)), &fixture.entity_math.artist_emb_0_dot_subset),
    ] {
        for (i, (&got, &want)) in v0.iter().take(16).zip(want16.iter()).enumerate() {
            assert!((got - want).abs() < 1e-4, "{name}_emb[0][{i}] mismatch: got={got} want={want}");
        }
        for (i, (&got, &want)) in dots.iter().zip(want_dots.iter()).enumerate() {
            assert!((got - want).abs() < 1e-4, "{name}_dot_subset[{i}] mismatch: got={got} want={want}");
        }
        assert_eq!(dots.len(), want_dots.len(), "{name}_dot_subset length");
    }
}
