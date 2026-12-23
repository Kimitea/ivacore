//! Runs the built binary on a generated WAV file.
use std::path::PathBuf;
use std::process::Command;

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ivacore-cli-test-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d.join(name)
}

fn write_input(path: &PathBuf, channels: u16, fs: u32, seconds: u32) {
    let spec = hound::WavSpec {
        channels,
        sample_rate: fs,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec).unwrap();
    let mut s: u32 = 12345;
    let mut noise = move || {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        (s >> 16) as f32 / 65536.0 - 0.5
    };
    for _ in 0..fs * seconds {
        let (a, b) = (noise(), noise());
        for c in 0..channels {
            let m = if c == 0 { a + 0.5 * b } else { 0.4 * a + b };
            w.write_sample((m * 8000.0) as i16).unwrap();
        }
    }
    w.finalize().unwrap();
}

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_ivacore")).args(args).output().unwrap()
}

#[test]
fn separates_into_float_wav_files() {
    let (input, prefix) = (tmp("in.wav"), tmp("out"));
    write_input(&input, 2, 16000, 3);
    let o = run(&[input.to_str().unwrap(), prefix.to_str().unwrap(), "--method", "auxiva"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    for k in 1..=2 {
        let r = hound::WavReader::open(format!("{}_{k}.wav", prefix.display())).unwrap();
        let s = r.spec();
        assert_eq!((s.channels, s.sample_rate, s.bits_per_sample), (1, 16000, 32));
        assert_eq!(s.sample_format, hound::SampleFormat::Float);
        assert_eq!(r.len(), 3 * 16000);
    }
}

#[test]
fn reports_usage_errors_with_exit_code_2() {
    for args in [&["only-one-argument"][..], &["a", "b", "--method", "nope"], &["missing.wav", "x"]]
    {
        let o = run(args);
        assert_eq!(o.status.code(), Some(2), "{args:?}");
        assert!(!o.stderr.is_empty());
    }
    let mono = tmp("mono.wav");
    write_input(&mono, 1, 16000, 1);
    let o = run(&[mono.to_str().unwrap(), "x"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("at least 2"));
}
