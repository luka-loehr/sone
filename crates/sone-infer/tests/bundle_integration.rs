//! Integration tests for unified FP16 `.safetensors` bundle framing,
//! metadata/alias normalization, zero-copy organ loading, and error handling.

use std::collections::BTreeMap;

use sone_infer::config::{BeatConfig, CochleaConfig, TympanumConfig};
use sone_infer::{
    BeatNet, BeatWorkspace, Cochlea, CochleaWorkspace, Sone, Tympanum, TympanumWorkspace,
    WeightFile, merge_bundle, random, st,
};

fn tiny_cochlea_config() -> CochleaConfig {
    let mut cfg = CochleaConfig::size("small").unwrap();
    cfg.dim = 16;
    cfg.blocks = 1;
    cfg.heads = 2;
    cfg.mask_hidden = 16;
    cfg.dilations = vec![1];
    cfg
}

fn tiny_tympanum_config() -> TympanumConfig {
    TympanumConfig {
        channels: 16,
        dilations: vec![1, 2],
        gru_layers: 1,
        gru_hidden: 12,
        ..TympanumConfig::default()
    }
}

fn tiny_beat_config(kind: sone_infer::BeatKind) -> BeatConfig {
    BeatConfig {
        kind,
        a_len: 16,
        b_len: 24,
        features: 24,
        lanes: 8,
        dim: 16,
        layers: 1,
        heads: 2,
        ff: 32,
    }
}

fn build_fp16_organs() -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let sc = tiny_cochlea_config();
    let tc = tiny_tympanum_config();
    let pc = tiny_beat_config(sone_infer::BeatKind::Cortex);
    let cc = tiny_beat_config(sone_infer::BeatKind::Cingulate);

    let sb = random::file("cochlea", &sc, &sc.tensor_shapes(), 101, true).unwrap();
    let tb = random::file("tympanum", &tc, &tc.tensor_shapes(), 102, true).unwrap();
    let pb = random::file("cortex", &pc, &pc.tensor_shapes(), 103, true).unwrap();
    let cb = random::file("cingulate", &cc, &cc.tensor_shapes(), 104, true).unwrap();
    (sb, tb, pb, cb)
}

fn build_raw_safetensors(header_json: &str, payload: &[u8]) -> Vec<u8> {
    let head = header_json.as_bytes();
    let mut bytes = Vec::with_capacity(8 + head.len() + payload.len());
    bytes.extend_from_slice(&(head.len() as u64).to_le_bytes());
    bytes.extend_from_slice(head);
    bytes.extend_from_slice(payload);
    bytes
}

#[test]
fn unified_fp16_bundle_header_alignment_metadata_and_parity() {
    let (sb, tb, pb, cb) = build_fp16_organs();
    let mut extra = BTreeMap::new();
    extra.insert("name".into(), "sone-test-fp16".into());
    extra.insert("precision".into(), "F16".into());
    extra.insert("organs".into(), "cochlea,tympanum,cortex,cingulate".into());

    let bundle = merge_bundle(
        &[
            ("cochlea", &sb),
            ("tympanum", &tb),
            ("cortex", &pb),
            ("cingulate", &cb),
        ],
        &extra,
    )
    .unwrap();

    // Verify 8-byte header framing and 8-byte aligned data section.
    assert!(bundle.len() > 8);
    let header_len = u64::from_le_bytes(bundle[..8].try_into().unwrap()) as usize;
    assert!((8 + header_len).is_multiple_of(8));
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&bundle[8..8 + header_len]).unwrap();

    let meta = header["__metadata__"].as_object().unwrap();
    assert_eq!(meta["model"].as_str(), Some("sone"));
    assert_eq!(meta["format"].as_str(), Some("sone-infer/1"));
    assert_eq!(meta["precision"].as_str(), Some("F16"));
    for organ in Sone::ORGANS {
        assert!(
            meta.contains_key(&format!("config.{organ}")),
            "missing config.{organ}"
        );
    }

    // Every tensor entry must be F16 with valid, in-bounds offsets.
    let data_len = bundle.len() - (8 + header_len);
    let mut tensor_count = 0usize;
    for (name, val) in &header {
        if name == "__metadata__" {
            continue;
        }
        tensor_count += 1;
        assert_eq!(val["dtype"].as_str(), Some("F16"), "tensor {name} not F16");
        let offsets = val["data_offsets"].as_array().unwrap();
        let start = offsets[0].as_u64().unwrap() as usize;
        let end = offsets[1].as_u64().unwrap() as usize;
        assert!(start <= end && end <= data_len, "bad offsets for {name}");
    }
    assert!(tensor_count > 40);

    // Zero-copy load all four organs and verify exact parity against solo checkpoints.
    let bundle_len = bundle.len();
    let sone = Sone::load(WeightFile::from_vec(bundle).unwrap()).unwrap();
    assert_eq!(sone.weights_bytes(), bundle_len);

    // Cochlea parity + mixture conservation
    let solo_cochlea = Cochlea::load(WeightFile::from_vec(sb).unwrap()).unwrap();
    let hop = sone.cochlea.config.hop;
    let len = hop * 8;
    let left: Vec<f32> = (0..len).map(|i| (i as f32 * 0.02).sin() * 0.4).collect();
    let right: Vec<f32> = (0..len).map(|i| (i as f32 * 0.03).cos() * 0.3).collect();
    let mut b_out = vec![[Vec::new(), Vec::new()]; 4];
    let mut s_out = vec![[Vec::new(), Vec::new()]; 4];
    sone.cochlea
        .separate_chunk(&mut CochleaWorkspace::default(), &left, &right, &mut b_out);
    solo_cochlea.separate_chunk(&mut CochleaWorkspace::default(), &left, &right, &mut s_out);
    assert_eq!(b_out, s_out);
    for i in 0..len {
        let sum_l: f32 = b_out.iter().map(|st| st[0][i]).sum();
        let sum_r: f32 = b_out.iter().map(|st| st[1][i]).sum();
        assert!((sum_l - left[i]).abs() < 1e-5);
        assert!((sum_r - right[i]).abs() < 1e-5);
    }

    // Tympanum parity
    let solo_tympanum = Tympanum::load(WeightFile::from_vec(tb).unwrap()).unwrap();
    let mono: Vec<f32> = (0..882 * 10)
        .map(|i| (i as f32 * 0.04).sin() * 0.5)
        .collect();
    let t1 = sone
        .tympanum
        .analyze(&mut TympanumWorkspace::default(), &mono);
    let t2 = solo_tympanum.analyze(&mut TympanumWorkspace::default(), &mono);
    assert_eq!(t1, t2);
    assert!((t1.key.iter().sum::<f32>() - 1.0).abs() < 1e-4);

    // Cortex & Cingulate parity
    let solo_cortex = BeatNet::load(WeightFile::from_vec(pb).unwrap()).unwrap();
    let pc = &sone.cortex.config;
    let a = vec![0.25; pc.a_len * pc.a_features()];
    let b = vec![-0.15; pc.b_len * pc.features];
    let g = vec![0.5; pc.globals()];
    assert_eq!(
        sone.cortex
            .forward_raw(&mut BeatWorkspace::default(), &a, &b, &g),
        solo_cortex.forward_raw(&mut BeatWorkspace::default(), &a, &b, &g)
    );

    let solo_cingulate = BeatNet::load(WeightFile::from_vec(cb).unwrap()).unwrap();
    let cc = &sone.cingulate.config;
    let ac = vec![0.1; cc.a_len * cc.a_features()];
    let bc = vec![-0.2; cc.b_len * cc.features];
    let gc = vec![0.3; cc.globals()];
    assert_eq!(
        sone.cingulate
            .forward_raw(&mut BeatWorkspace::default(), &ac, &bc, &gc),
        solo_cingulate.forward_raw(&mut BeatWorkspace::default(), &ac, &bc, &gc)
    );
}

#[test]
fn merge_bundle_migrates_legacy_organ_aliases() {
    let sc = tiny_cochlea_config();
    let tc = tiny_tympanum_config();
    let pc = tiny_beat_config(sone_infer::BeatKind::Cortex);
    let cc = tiny_beat_config(sone_infer::BeatKind::Cingulate);

    let sb = random::file("stems", &sc, &sc.tensor_shapes(), 201, true).unwrap();
    let tb = random::file("ear", &tc, &tc.tensor_shapes(), 202, true).unwrap();
    let pb = random::file("plan", &pc, &pc.tensor_shapes(), 203, true).unwrap();
    let cb = random::file("critic", &cc, &cc.tensor_shapes(), 204, true).unwrap();

    let bundle = merge_bundle(
        &[
            ("cochlea", &sb),
            ("tympanum", &tb),
            ("cortex", &pb),
            ("cingulate", &cb),
        ],
        &BTreeMap::new(),
    )
    .unwrap();

    let wf = WeightFile::from_vec(bundle).unwrap();
    assert_eq!(wf.metadata.get("model").map(String::as_str), Some("sone"));
    assert!(wf.metadata["config.cortex"].contains("\"kind\":\"cortex\""));
    assert!(wf.metadata["config.cingulate"].contains("\"kind\":\"cingulate\""));
    let _sone = Sone::load(wf).unwrap();
}

#[test]
fn malformed_safetensors_headers_fail_cleanly_without_panicking() {
    // 1. Truncated below 8-byte header length prefix
    assert!(WeightFile::from_vec(vec![]).is_err());
    assert!(WeightFile::from_vec(vec![1, 2, 3, 4]).is_err());

    // 2. Header length larger than buffer
    let mut bad_len = Vec::new();
    bad_len.extend_from_slice(&1024u64.to_le_bytes());
    bad_len.extend_from_slice(b"{}");
    assert!(WeightFile::from_vec(bad_len).is_err());

    // 3. Header length overflow (u64::MAX and u64::MAX - 3)
    for overflow in [u64::MAX, u64::MAX - 3] {
        let mut buf = overflow.to_le_bytes().to_vec();
        buf.extend_from_slice(b"{}");
        assert!(WeightFile::from_vec(buf).is_err());
    }

    // 4. Corrupt JSON header
    assert!(WeightFile::from_vec(build_raw_safetensors("{not-valid-json", &[])).is_err());

    // 5. Missing shape
    let no_shape = build_raw_safetensors(r#"{"w":{"dtype":"F16","data_offsets":[0,2]}}"#, &[0, 0]);
    assert!(WeightFile::from_vec(no_shape).is_err());

    // 6. Invalid shape dimension (negative or string)
    let neg_shape = build_raw_safetensors(
        r#"{"w":{"dtype":"F16","shape":[-1],"data_offsets":[0,2]}}"#,
        &[0, 0],
    );
    assert!(WeightFile::from_vec(neg_shape).is_err());

    // 7. Shape product overflow
    let huge_shape = build_raw_safetensors(
        r#"{"w":{"dtype":"F16","shape":[18446744073709551615,2],"data_offsets":[0,0]}}"#,
        &[],
    );
    assert!(WeightFile::from_vec(huge_shape).is_err());

    // 8. Wrong number of data_offsets (0, 1, or 3 entries)
    for offsets in ["[]", "[0]", "[0,2,4]"] {
        let hdr = format!(r#"{{"w":{{"dtype":"F16","shape":[1],"data_offsets":{offsets}}}}}"#);
        assert!(WeightFile::from_vec(build_raw_safetensors(&hdr, &[0, 0, 0, 0])).is_err());
    }

    // 9. Inverted or out-of-bounds data_offsets
    let inverted = build_raw_safetensors(
        r#"{"w":{"dtype":"F16","shape":[1],"data_offsets":[4,2]}}"#,
        &[0; 8],
    );
    assert!(WeightFile::from_vec(inverted).is_err());

    let oob = build_raw_safetensors(
        r#"{"w":{"dtype":"F16","shape":[4],"data_offsets":[0,8]}}"#,
        &[0; 4],
    );
    assert!(WeightFile::from_vec(oob).is_err());

    // 10. Unsupported dtype
    let bad_dtype = build_raw_safetensors(
        r#"{"w":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#,
        &[0; 2],
    );
    assert!(WeightFile::from_vec(bad_dtype).is_err());

    // 11. Shape/byte-length mismatch (shape [4] F16 needs 8 bytes, given 4)
    let mismatch = build_raw_safetensors(
        r#"{"w":{"dtype":"F16","shape":[4],"data_offsets":[0,4]}}"#,
        &[0; 4],
    );
    assert!(WeightFile::from_vec(mismatch).is_err());
}

#[test]
fn bundle_validation_rejects_wrong_model_missing_organs_and_extra_tensors() {
    let (sb, tb, pb, _cb) = build_fp16_organs();

    // Passing a single-organ checkpoint to Sone::load must fail cleanly.
    let err = Sone::load(WeightFile::from_vec(sb.clone()).unwrap())
        .err()
        .expect("single-organ file must not load as unified bundle")
        .to_string();
    assert!(
        err.contains("not unified sone bundle"),
        "unexpected error: {err}"
    );

    // merge_bundle rejects mismatched stage vs checkpoint model metadata.
    let err = merge_bundle(&[("cochlea", &tb)], &BTreeMap::new())
        .expect_err("mismatched organ should fail")
        .to_string();
    assert!(
        err.contains("expected model=cochlea"),
        "unexpected error: {err}"
    );

    // Bundle missing one organ's metadata fails cleanly on Sone::load.
    let partial = merge_bundle(
        &[("cochlea", &sb), ("tympanum", &tb), ("cortex", &pb)],
        &BTreeMap::new(),
    )
    .unwrap();
    let err = Sone::load(WeightFile::from_vec(partial).unwrap())
        .err()
        .expect("missing cingulate should fail")
        .to_string();
    assert!(err.contains("config.cingulate"), "unexpected error: {err}");

    // Bundle containing an unexpected/unprefixed tensor fails cleanly.
    let mut meta = BTreeMap::new();
    meta.insert("model".into(), "sone".into());
    let stray = st::write(
        &[("stray.weight".into(), vec![2], vec![1.0, 2.0])],
        true,
        &meta,
    )
    .unwrap();
    let err = Sone::load(WeightFile::from_vec(stray).unwrap())
        .err()
        .expect("stray tensor should fail")
        .to_string();
    assert!(err.contains("unexpected tensor"), "unexpected error: {err}");
}
