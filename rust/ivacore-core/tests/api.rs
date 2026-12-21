//! Behaviour that pure-Rust users rely on; numerical agreement is tested from Python.
use ivacore_core::{
    estimate, identity, project_back, Dims, EstimateOptions, Method, Mode, OnlineConfig,
    OnlineSeparator, Startup, StftConfig, C64,
};

#[test]
fn silence_keeps_the_identity() {
    let d = Dims { freqs: 9, channels: 2, frames: 20 };
    let x = vec![C64::new(0.0, 0.0); d.len()];
    let w = estimate(&x, d, None, EstimateOptions::default()).unwrap();
    assert_eq!(w, identity(9, 2));
    assert!(project_back(&w, &x, d, false).iter().all(|v| v.norm() == 0.0));
}

#[test]
fn bad_input_is_an_error() {
    let d = Dims { freqs: 9, channels: 1, frames: 20 };
    let x = vec![C64::new(0.0, 0.0); d.len()];
    assert!(estimate(&x, d, None, EstimateOptions::default()).is_err());
    assert!(StftConfig::new(1000, 300).is_err());
}

#[test]
fn online_output_is_as_long_as_the_input() {
    let mut s = OnlineSeparator::new(OnlineConfig {
        method: Method::TvgIss,
        stft: StftConfig::new(256, 64).unwrap(),
        start_frames: 20,
        update_frames: 10,
        buffer_frames: 40,
        mode: Mode::Causal,
        startup: Startup::Delayed,
        normalize: true,
        channels: 2,
        sources: 2,
    });
    let x: Vec<f64> = (0..10_000).map(|i| (i as f64 * 0.37).sin() * (i % 7) as f64).collect();
    let mut out = Vec::new();
    for chunk in x.chunks(222) {
        out.extend(s.process(chunk).unwrap());
    }
    out.extend(s.flush().unwrap());
    assert_eq!(out.len(), x.len());
    assert!(out.iter().all(|v| v.is_finite()));
}

#[test]
fn three_channels_give_three_outputs() {
    let d = Dims { freqs: 9, channels: 3, frames: 40 };
    let x: Vec<C64> =
        (0..d.len()).map(|i| C64::new((i as f64 * 0.73).sin(), (i as f64 * 1.91).cos())).collect();
    let w = estimate(&x, d, None, EstimateOptions::default()).unwrap();
    assert_eq!(w.len(), 9 * 3 * 3);
    assert_eq!(project_back(&w, &x, d, false).len(), d.len());
}
