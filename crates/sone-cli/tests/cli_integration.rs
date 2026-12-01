//! Integration tests for the unified `sone` CLI (`crates/sone-cli`):
//! - QuickStart argument and option validation
//! - Synthetic 44.1 kHz WAV (stereo and mono) end-to-end separation round-trip
//!   against a tiny synthetic FP16 unified bundle (exact mixture conservation)
//! - Sample-rate and corrupt checkpoint error handling

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use sone_infer::config::{BeatConfig, CochleaConfig, TympanumConfig};
use sone_infer::{BeatKind, merge_bundle, random};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("sone-cli-it-{label}-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn sone_bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_sone"))
}

fn write_wav16(path: &Path, sample_rate: u32, channels: u16, samples: &[f32]) {
    let spec = hound::WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec).unwrap();
    for &s in samples {
        w.write_sample((s * 32767.0).round().clamp(-32768.0, 32767.0) as i16)
            .unwrap();
    }
    w.finalize().unwrap();
}

fn read_wav16_stereo(path: &Path) -> (hound::WavSpec, Vec<[f32; 2]>) {
    let mut r = hound::WavReader::open(path).unwrap();
    let spec = r.spec();
    let raw: Vec<i16> = r.samples::<i16>().map(|s| s.unwrap()).collect();
    assert_eq!(spec.channels, 2);
    let frames = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[l, r]| [f32::from(l) / 32767.0, f32::from(r) / 32767.0])
        .collect();
    (spec, frames)
}

fn build_tiny_fp16_bundle(with_organs_meta: bool) -> Vec<u8> {
    let mut sc = CochleaConfig::size("small").unwrap();
    sc.dim = 16;
    sc.blocks = 1;
    sc.heads = 2;
    sc.mask_hidden = 16;
    sc.dilations = vec![1];

    let tc = TympanumConfig {
        channels: 16,
        dilations: vec![1, 2],
        gru_layers: 1,
        gru_hidden: 12,
        ..TympanumConfig::default()
    };
    let pc = BeatConfig {
        kind: BeatKind::Cortex,
        a_len: 16,
        b_len: 24,
        features: 24,
        lanes: 8,
        dim: 16,
        layers: 1,
        heads: 2,
        ff: 32,
    };
    let cc = BeatConfig {
        kind: BeatKind::Cingulate,
        ..pc.clone()
    };

    let sb = random::file("cochlea", &sc, &sc.tensor_shapes(), 11, true).unwrap();
    let tb = random::file("tympanum", &tc, &tc.tensor_shapes(), 12, true).unwrap();
    let pb = random::file("cortex", &pc, &pc.tensor_shapes(), 13, true).unwrap();
    let cb = random::file("cingulate", &cc, &cc.tensor_shapes(), 14, true).unwrap();

    let mut extra = BTreeMap::new();
    if with_organs_meta {
        extra.insert("organs".into(), "cochlea,tympanum,cortex,cingulate".into());
    }
    merge_bundle(
        &[
            ("cochlea", &sb),
            ("tympanum", &tb),
            ("cortex", &pb),
            ("cingulate", &cb),
        ],
        &extra,
    )
    .unwrap()
}

#[test]
fn cli_help_and_unknown_command_validation() {
    for args in [&[][..], &["--help"], &["-h"], &["help"]] {
        let out = sone_bin().args(args).output().unwrap();
        assert!(out.status.success(), "args {args:?} failed");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("sone transition"),
            "missing transition in usage"
        );
        assert!(stdout.contains("sone stems"), "missing stems in usage");
    }

    let bad = sone_bin().arg("not-a-subcommand").output().unwrap();
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(
        stderr.contains("unknown command"),
        "expected unknown command error, got: {stderr}"
    );
}

#[test]
fn cli_quickstart_arg_validation_errors() {
    let cases: &[(&[&str], &str)] = &[
        (&["transition"], "usage: sone transition"),
        (
            &[
                "transition",
                "only_a.wav",
                "--model",
                "m.st",
                "--out",
                "o.wav",
            ],
            "usage: sone transition",
        ),
        (
            &["transition", "a.wav", "b.wav", "--out", "o.wav"],
            "--model",
        ),
        (
            &["transition", "a.wav", "b.wav", "--model", "m.st"],
            "--out",
        ),
        (
            &[
                "transition",
                "a.wav",
                "b.wav",
                "--model",
                "m.st",
                "--out",
                "o.wav",
                "--bogus",
                "1",
            ],
            "unknown option --bogus",
        ),
        (
            &[
                "transition",
                "a.wav",
                "b.wav",
                "--model",
                "m.st",
                "--out",
                "o.wav",
                "--window-s",
                "-5",
            ],
            "--window-s",
        ),
        (
            &[
                "transition",
                "a.wav",
                "b.wav",
                "--model",
                "m.st",
                "--out",
                "o.wav",
                "--window-s",
                "NaN",
            ],
            "--window-s",
        ),
        (&["stems"], "usage: sone stems"),
        (&["stems", "song.wav", "--out", "out_dir"], "--model"),
        (&["stems", "song.wav", "--model", "m.st"], "--out"),
        (&["stems", "song.wav", "--model"], "needs a value"),
    ];

    for &(argv, expected) in cases {
        let out = sone_bin().args(argv).output().unwrap();
        assert!(
            !out.status.success(),
            "expected failure for argv {argv:?}, stdout={}, stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(expected),
            "argv {argv:?}: expected stderr containing {expected:?}, got: {stderr}"
        );
    }
}

#[test]
fn cli_stems_synthetic_wav_round_trip_stereo_and_mono() {
    let tmp = TempDir::new("wav-roundtrip");
    // Build a unified FP16 bundle WITHOUT the optional `organs` metadata key to
    // verify `sone stems` detects unified bundles from `model = "sone"` directly.
    let bundle_path = tmp.path().join("tiny-f16.safetensors");
    std::fs::write(&bundle_path, build_tiny_fp16_bundle(false)).unwrap();

    // 1. Stereo 44.1 kHz synthetic WAV (0.25 s, 11025 frames)
    let frames = 11_025usize;
    let mut stereo_interleaved = Vec::with_capacity(frames * 2);
    let mut expected_stereo = Vec::with_capacity(frames);
    for i in 0..frames {
        let t = i as f32 / 44_100.0;
        let l = 0.35 * (2.0 * std::f32::consts::PI * 220.0 * t).sin();
        let r = 0.25 * (2.0 * std::f32::consts::PI * 440.0 * t).cos();
        stereo_interleaved.push(l);
        stereo_interleaved.push(r);
        expected_stereo.push([l, r]);
    }
    let stereo_wav = tmp.path().join("stereo_44k.wav");
    write_wav16(&stereo_wav, 44_100, 2, &stereo_interleaved);

    let out_stereo = tmp.path().join("stems_stereo");
    let res = sone_bin()
        .args([
            "stems",
            stereo_wav.to_str().unwrap(),
            "--model",
            bundle_path.to_str().unwrap(),
            "--out",
            out_stereo.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "sone stems (stereo) failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    let mut stems = Vec::new();
    for name in ["vocals", "drums", "bass", "other"] {
        let p = out_stereo.join(format!("{name}.wav"));
        assert!(p.exists(), "missing output stem {}", p.display());
        let (spec, data) = read_wav16_stereo(&p);
        assert_eq!(spec.sample_rate, 44_100);
        assert_eq!(spec.bits_per_sample, 16);
        assert_eq!(data.len(), frames);
        stems.push(data);
    }

    // Mixture conservation across the 16-bit WAV round-trip: sum(4 stems) == input.
    let mut max_err = 0.0f32;
    for (i, &[el, er]) in expected_stereo.iter().enumerate() {
        let sl: f32 = stems.iter().map(|s| s[i][0]).sum();
        let sr: f32 = stems.iter().map(|s| s[i][1]).sum();
        max_err = max_err.max((sl - el).abs()).max((sr - er).abs());
    }
    assert!(
        max_err < 3e-4,
        "WAV round-trip mixture conservation error too high: {max_err}"
    );

    // 2. Mono 44.1 kHz synthetic WAV -> duplicated to stereo with exact conservation.
    let mono_samples: Vec<f32> = (0..4_096)
        .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 330.0 * i as f32 / 44_100.0).sin())
        .collect();
    let mono_wav = tmp.path().join("mono_44k.wav");
    write_wav16(&mono_wav, 44_100, 1, &mono_samples);

    let out_mono = tmp.path().join("stems_mono");
    let res_mono = sone_bin()
        .args([
            "stems",
            mono_wav.to_str().unwrap(),
            "--model",
            bundle_path.to_str().unwrap(),
            "--out",
            out_mono.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        res_mono.status.success(),
        "sone stems (mono) failed: {}",
        String::from_utf8_lossy(&res_mono.stderr)
    );
    let mono_stems: Vec<Vec<[f32; 2]>> = ["vocals", "drums", "bass", "other"]
        .iter()
        .map(|name| read_wav16_stereo(&out_mono.join(format!("{name}.wav"))).1)
        .collect();
    for (i, &m) in mono_samples.iter().enumerate() {
        let sl: f32 = mono_stems.iter().map(|s| s[i][0]).sum();
        let sr: f32 = mono_stems.iter().map(|s| s[i][1]).sum();
        assert!((sl - m).abs() < 3e-4 && (sr - m).abs() < 3e-4);
    }
}

#[test]
fn cli_rejects_wrong_sample_rate_and_corrupt_bundle() {
    let tmp = TempDir::new("error-paths");
    let bundle_path = tmp.path().join("tiny-f16.safetensors");
    std::fs::write(&bundle_path, build_tiny_fp16_bundle(true)).unwrap();

    // 48 kHz WAV must be rejected with clear resampling guidance.
    let wav_48k = tmp.path().join("wrong_48k.wav");
    write_wav16(&wav_48k, 48_000, 2, &vec![0.1f32; 2048]);

    let out = sone_bin()
        .args([
            "stems",
            wav_48k.to_str().unwrap(),
            "--model",
            bundle_path.to_str().unwrap(),
            "--out",
            tmp.path().join("out_48k").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("48000 Hz") && stderr.contains("44100 Hz"),
        "expected sample-rate error, got: {stderr}"
    );

    // Corrupt / truncated safetensors file must fail cleanly without panicking.
    let corrupt_path = tmp.path().join("corrupt.safetensors");
    std::fs::write(&corrupt_path, [0xffu8; 12]).unwrap();
    let out_corrupt = sone_bin()
        .args([
            "stems",
            wav_48k.to_str().unwrap(),
            "--model",
            corrupt_path.to_str().unwrap(),
            "--out",
            tmp.path().join("out_corrupt").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!out_corrupt.status.success());
    let stderr_corrupt = String::from_utf8_lossy(&out_corrupt.stderr);
    assert!(
        stderr_corrupt.contains("weights:"),
        "expected weights parse error, got: {stderr_corrupt}"
    );
}
