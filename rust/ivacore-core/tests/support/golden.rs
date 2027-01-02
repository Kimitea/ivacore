//! Reading the shared test data in `tests/golden` (see `cases.txt` there). Used by the golden tests
//! of the library and of the command.
#![allow(dead_code)]
use std::io::Write;
use std::path::PathBuf;

pub struct Case {
    pub name: String,
    pub input: String,
    pub expected: String,
    pub tol: f64,
    pub args: Vec<String>,
}

pub fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden")
}

pub fn cases() -> Vec<Case> {
    let text = std::fs::read_to_string(dir().join("cases.txt")).expect("tests/golden/cases.txt");
    let cases: Vec<Case> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            Case {
                name: f[0].into(),
                input: f[1].into(),
                expected: f[2].into(),
                tol: f[3].parse().expect("tolerance"),
                args: f[4..].iter().map(|s| s.to_string()).collect(),
            }
        })
        .collect();
    assert!(!cases.is_empty());
    cases
}

/// Samples `[sample][channel]` scaled to [-1, 1) as the command reads them, channels, rate.
pub fn read_wav(path: &PathBuf) -> (Vec<f64>, usize, u32) {
    let mut r = hound::WavReader::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let s = r.spec();
    let x = match s.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().map(|v| f64::from(v.unwrap())).collect(),
        hound::SampleFormat::Int => {
            let scale = (1u64 << (s.bits_per_sample - 1)) as f64;
            r.samples::<i32>().map(|v| f64::from(v.unwrap()) / scale).collect()
        }
    };
    (x, usize::from(s.channels), s.sample_rate)
}

/// The files `prefix_1.wav`, `prefix_2.wav`, ... as one signal each.
pub fn read_outputs(prefix: &std::path::Path) -> Vec<Vec<f64>> {
    let mut out = Vec::new();
    loop {
        let p = PathBuf::from(format!("{}_{}.wav", prefix.display(), out.len() + 1));
        if !p.exists() {
            return out;
        }
        out.push(read_wav(&p).0);
    }
}

/// ||y - r|| / ||r|| over all outputs together.
pub fn rel_error(y: &[Vec<f64>], r: &[Vec<f64>]) -> f64 {
    assert_eq!(y.len(), r.len(), "number of outputs");
    let (mut d, mut n) = (0.0, 0.0);
    for (a, b) in y.iter().zip(r) {
        assert_eq!(a.len(), b.len(), "output length");
        for (u, v) in a.iter().zip(b) {
            d += (u - v) * (u - v);
            n += v * v;
        }
    }
    (d / n).sqrt()
}

/// Adds a row to `$IVACORE_CONSISTENCY_OUT` for docs/consistency.md (tests/consistency.py).
pub fn record(id: &str, error: f64) {
    if let Ok(path) = std::env::var("IVACORE_CONSISTENCY_OUT") {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap();
        f.write_all(format!("{id}\t{error:.3e}\n").as_bytes()).unwrap();
    }
}
