//! The shared test data in `tests/golden`, without Python: the library gives the expected outputs
//! when called the way the command calls it.
mod support;
use support::golden;

use ivacore_core::{
    separate_counting, separate_dropping, EstimateOptions, Method, Mode, OnlineConfig,
    OnlineSeparator, Startup, StftConfig,
};

/// The command's defaults (`ivacore-cli`, `STFTConfig.for_sample_rate` and `ivacore.cli`).
fn run(x: &[f64], channels: usize, fs: u32, args: &[String]) -> Vec<Vec<f64>> {
    let mut method = Method::SsBandTvg;
    let (mut online, mut drop_weak, mut normalize, mut sources) = (false, None, true, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--method" => method = it.next().unwrap().parse().unwrap(),
            "--online" => online = true,
            "--no-drop-weak" => drop_weak = Some(false),
            "--drop-weak" => drop_weak = Some(true),
            "--no-normalize" => normalize = false,
            "--sources" => sources = Some(it.next().unwrap().parse::<usize>().unwrap()),
            other => panic!("option {other} is not handled by this test"),
        }
    }
    let nfft = 1usize << (0.512 * f64::from(fs)).log2().round_ties_even() as u32;
    let cfg = StftConfig::new(nfft, nfft / 4).unwrap();
    let n_src = sources.unwrap_or(channels);
    let (y, n_out) = if online {
        let frames = |s: f64| ((s * f64::from(fs) / cfg.hop as f64) as usize).max(1);
        let mut s = OnlineSeparator::new(OnlineConfig {
            method,
            stft: cfg,
            start_frames: frames(4.0),
            update_frames: frames(2.0),
            buffer_frames: frames(8.0),
            mode: Mode::Causal,
            startup: Startup::Delayed,
            normalize,
            channels,
            sources: n_src,
        });
        let mut y = s.process(x).unwrap();
        y.extend(s.flush().unwrap());
        (y, n_src)
    } else if drop_weak.unwrap_or(sources.is_none()) {
        let o = EstimateOptions { method, n_iter: None, normalize, sources: None };
        separate_counting(x, channels, cfg, o).unwrap()
    } else {
        let o = EstimateOptions { method, n_iter: None, normalize, sources: Some(n_src) };
        (separate_dropping(x, channels, cfg, o, 0).unwrap(), n_src)
    };
    // the command writes 32-bit float files
    (0..n_out)
        .map(|k| y.iter().skip(k).step_by(n_out).map(|&v| f64::from(v as f32)).collect())
        .collect()
}

#[test]
fn library_gives_the_expected_outputs() {
    let mut worst = 0.0f64;
    for c in golden::cases() {
        let (x, channels, fs) = golden::read_wav(&golden::dir().join(&c.input));
        let y = run(&x, channels, fs, &c.args);
        let err = golden::rel_error(&y, &golden::read_outputs(&golden::dir().join(&c.expected)));
        assert!(err <= c.tol, "{}: {err:.3e} > {}", c.name, c.tol);
        worst = worst.max(err);
    }
    golden::record("golden/rust", worst);
}
