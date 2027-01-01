//! `ivacore input.wav [output_prefix] [--method ...] [--online]`: the command line tool as one static
//! binary. Same options and output as the Python command (`ivacore.cli`); WAV files only.
use std::process::ExitCode;

use ivacore_core::{
    estimate_noise, separate_counting, separate_dropping, EstimateOptions, Method, Mode,
    OnlineConfig, OnlineSeparator, Startup, Stft, StftConfig,
};

const VERSION: &str = match option_env!("IVACORE_VERSION") {
    Some(v) => v,
    None => env!("CARGO_PKG_VERSION"),
};

const METHODS: [&str; 7] =
    ["ss-band-tvg", "ss-band-tvg-fast", "tvg-band", "ss-tvg", "tvg-iss", "laplace-iss", "auxiva"];

const USAGE: &str =
    "usage: ivacore [-h] [--version] [--method METHOD] [--sources SOURCES] [--online]
               [--no-normalize] [--noise-outputs N] [--drop-weak | --no-drop-weak] [--noise-info] [--backend {auto,rust}]
               input [prefix]";

const HELP: &str =
    "Separate an M-channel recording into its sources: by default the sources are counted
(--no-drop-weak: one per channel; --sources: a given number).

positional arguments:
  input                 WAV file (16/24/32-bit integer or 32-bit float PCM), at least 2 channels
  prefix                writes PREFIX_1.wav ... PREFIX_N.wav (one per source, 32-bit float) in the
                        current directory; default: the input file name without its extension

options:
  -h, --help            show this help message and exit
  --version             show the version and exit
  --method METHOD       ss-band-tvg (default), ss-band-tvg-fast, tvg-band, ss-tvg, tvg-iss,
                        laplace-iss, auxiva
  --sources SOURCES     number of sources (default: one per channel)
  --online              block-online processing
  --no-normalize        do not rescale the outputs after every iteration
  --noise-outputs N     estimate N more outputs than sources and drop the N that look least like
                        speech (for strong point noise; needs sources + N <= channels; not with
                        --online)
  --drop-weak, --no-drop-weak
                        separate into more outputs than sources and keep only those that look like
                        sources (weak outputs, copies and steady noise are dropped); the number of
                        files written then depends on the recording. On by default, unless
                        --sources, --noise-outputs or --online is given; --no-drop-weak writes one
                        file per channel as before
  --noise-info          print the estimated SNR of the recording to stderr (changes no output)
  --backend {auto,rust} accepted for compatibility with the Python command; this binary always
                        uses the Rust implementation";

#[derive(Debug, PartialEq)]
struct Args {
    input: String,
    prefix: String,
    method: String,
    sources: Option<usize>,
    online: bool,
    normalize: bool,
    noise_outputs: usize,
    drop_weak: Option<bool>,
    noise_info: bool,
}

enum Parsed {
    Run(Args),
    Exit(String), // printed on stdout, exit 0
}

/// argparse-like: options anywhere, `--opt value` or `--opt=value`.
fn parse(argv: &[String]) -> Result<Parsed, String> {
    let mut method = "ss-band-tvg".to_string();
    let (mut sources, mut online, mut normalize) = (None, false, true);
    let (mut noise_outputs, mut noise_info) = (0usize, false);
    let mut drop_weak = None;
    let mut pos: Vec<String> = Vec::new();
    let mut it = argv.iter();
    while let Some(a) = it.next() {
        let (key, inline) = match a.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k, Some(v.to_string())),
            _ => (a.as_str(), None),
        };
        let mut value = |name: &str| -> Result<String, String> {
            inline
                .clone()
                .or_else(|| it.next().cloned())
                .ok_or_else(|| format!("argument {name}: expected one argument"))
        };
        match key {
            "-h" | "--help" => return Ok(Parsed::Exit(format!("{USAGE}\n\n{HELP}"))),
            "--version" => return Ok(Parsed::Exit(VERSION.to_string())),
            "--method" => {
                method = value("--method")?;
                if !METHODS.contains(&method.as_str()) {
                    return Err(format!(
                        "argument --method: invalid choice: '{method}' (choose from {})",
                        METHODS.join(", ")
                    ));
                }
            }
            "--sources" => {
                let v = value("--sources")?;
                sources = Some(
                    v.parse::<usize>()
                        .map_err(|_| format!("argument --sources: invalid int value: '{v}'"))?,
                );
            }
            "--online" => online = true,
            "--no-normalize" => normalize = false,
            "--noise-info" => noise_info = true,
            "--drop-weak" => drop_weak = Some(true),
            "--no-drop-weak" => drop_weak = Some(false),
            "--noise-outputs" => {
                let v = value("--noise-outputs")?;
                noise_outputs = v.parse::<usize>().map_err(|_| {
                    format!("argument --noise-outputs: invalid int value: '{v}'")
                })?;
            }
            "--backend" => match value("--backend")?.as_str() {
                "auto" | "rust" => {}
                "numpy" => return Err("--backend numpy needs the Python command; this binary only has the Rust implementation".into()),
                v => return Err(format!("argument --backend: invalid choice: '{v}' (choose from auto, rust)")),
            },
            s if s.starts_with('-') && s.len() > 1 => return Err(format!("unrecognized arguments: {s}")),
            _ => pos.push(a.clone()),
        }
    }
    match pos.len() {
        1 | 2 => {
            let input = pos[0].clone();
            let prefix = pos.get(1).cloned().unwrap_or_else(|| default_prefix(&input));
            Ok(Parsed::Run(Args {
                input,
                prefix,
                method,
                sources,
                online,
                normalize,
                noise_outputs,
                drop_weak,
                noise_info,
            }))
        }
        0 => Err("the following arguments are required: input".into()),
        _ => Err(format!("unrecognized arguments: {}", pos[2..].join(" "))),
    }
}

/// Input file name without its directory and extension (`dir/a.wav` -> `a`).
fn default_prefix(input: &str) -> String {
    std::path::Path::new(input)
        .file_stem()
        .map_or_else(|| "out".into(), |s| s.to_string_lossy().into_owned())
}

/// About 512 ms window, 75 % overlap (STFTConfig.for_sample_rate in Python).
fn stft_config(fs: u32) -> Result<StftConfig, String> {
    let nfft = 1usize << (0.512 * f64::from(fs)).log2().round_ties_even() as u32;
    StftConfig::new(nfft, nfft / 4).map_err(|e| e.to_string())
}

fn read_wav(path: &str) -> Result<(Vec<f64>, usize, u32), String> {
    use hound::SampleFormat::{Float, Int};
    let mut r = hound::WavReader::open(path)
        .map_err(|e| format!("cannot read {path}: {e} (only WAV files are supported)"))?;
    let s = r.spec();
    let samples: Result<Vec<f64>, hound::Error> = match (s.sample_format, s.bits_per_sample) {
        (Float, 32) => r.samples::<f32>().map(|v| v.map(f64::from)).collect(),
        (Int, bits @ (8 | 16 | 24 | 32)) => {
            let scale = (1u64 << (bits - 1)) as f64;
            r.samples::<i32>().map(|v| v.map(|v| f64::from(v) / scale)).collect()
        }
        (f, b) => return Err(format!("{path}: unsupported WAV format ({f:?}, {b} bits)")),
    };
    Ok((
        samples.map_err(|e| format!("cannot read {path}: {e}"))?,
        usize::from(s.channels),
        s.sample_rate,
    ))
}

fn write_wav(path: &str, y: &[f64], channels: usize, k: usize, fs: u32) -> Result<(), String> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: fs,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut w =
        hound::WavWriter::create(path, spec).map_err(|e| format!("cannot write {path}: {e}"))?;
    for frame in y.chunks_exact(channels) {
        w.write_sample(frame[k] as f32).map_err(|e| format!("cannot write {path}: {e}"))?;
    }
    w.finalize().map_err(|e| format!("cannot write {path}: {e}"))
}

/// The line `--noise-info` prints (the same text as the Python command).
fn noise_line(snr_db: f64, tone_bins: usize, tone_fraction: f64) -> String {
    let mut line = format!("noise: estimated SNR {snr_db:.1} dB");
    if tone_bins > 0 {
        line += &format!(
            ", steady tones in {tone_bins} bins ({:.1}% of the power)",
            100.0 * tone_fraction
        );
    }
    line
}

fn run(a: &Args) -> Result<(), String> {
    let (x, channels, fs) = read_wav(&a.input)?;
    if channels < 2 {
        return Err(format!("input has {channels} channel; at least 2 are required"));
    }
    let n_src = a.sources.unwrap_or(channels);
    if !(2..=channels).contains(&n_src) {
        return Err(format!("--sources must be between 2 and {channels}"));
    }
    let method: Method = a.method.parse().map_err(|e: ivacore_core::Error| e.to_string())?;
    let cfg = stft_config(fs)?;
    if a.noise_outputs > 0 && (a.online || n_src + a.noise_outputs > channels) {
        return Err(if a.online {
            "--noise-outputs does not work with --online".to_string()
        } else {
            format!("--noise-outputs must be between 0 and {}", channels - n_src)
        });
    }
    let fixed_count = a.online || a.noise_outputs > 0 || a.sources.is_some();
    if a.drop_weak == Some(true) && fixed_count {
        return Err(
            "--drop-weak cannot be combined with --online, --sources or --noise-outputs".into()
        );
    }
    let drop_weak = a.drop_weak.unwrap_or(!fixed_count);
    if a.noise_info {
        let (spec, d) = Stft::new(cfg).forward(&x, channels);
        eprintln!(
            "{}",
            match estimate_noise(&spec, d) {
                Ok(e) => noise_line(e.snr_db, e.tone_bins, e.tone_fraction),
                Err(_) => "noise: recording too short for an estimate".to_string(),
            }
        );
    }
    let mut n_out = n_src;
    let y = if a.online {
        let frames = |s: f64| ((s * f64::from(fs) / cfg.hop as f64) as usize).max(1);
        let mut s = OnlineSeparator::new(OnlineConfig {
            method,
            stft: cfg,
            start_frames: frames(4.0),
            update_frames: frames(2.0),
            buffer_frames: frames(8.0),
            mode: Mode::Causal,
            startup: Startup::Delayed,
            normalize: a.normalize,
            channels,
            sources: n_src,
        });
        let mut y = s.process(&x).map_err(|e| e.to_string())?;
        y.extend(s.flush().map_err(|e| e.to_string())?);
        y
    } else if drop_weak {
        let o = EstimateOptions { method, n_iter: None, normalize: a.normalize, sources: None };
        let (y, kept) = separate_counting(&x, channels, cfg, o).map_err(|e| e.to_string())?;
        n_out = kept;
        y
    } else {
        let o =
            EstimateOptions { method, n_iter: None, normalize: a.normalize, sources: Some(n_src) };
        separate_dropping(&x, channels, cfg, o, a.noise_outputs).map_err(|e| e.to_string())?
    };
    for k in 0..n_out {
        write_wav(&format!("{}_{}.wav", a.prefix, k + 1), &y, n_out, k, fs)?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    match parse(&argv) {
        Ok(Parsed::Exit(text)) => {
            println!("{text}");
            ExitCode::SUCCESS
        }
        Ok(Parsed::Run(a)) => match run(&a) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("ivacore: error: {e}");
                ExitCode::from(2)
            }
        },
        Err(e) => {
            eprintln!("{USAGE}\nivacore: error: {e}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn parses_options_anywhere() {
        let Ok(Parsed::Run(a)) = parse(&p("in.wav --method=auxiva out --online --sources 2"))
        else {
            panic!()
        };
        assert_eq!(
            a,
            Args {
                input: "in.wav".into(),
                prefix: "out".into(),
                method: "auxiva".into(),
                sources: Some(2),
                online: true,
                normalize: true,
                noise_outputs: 0,
                drop_weak: None,
                noise_info: false
            }
        );
    }

    #[test]
    fn default_prefix_is_input_stem() {
        let Ok(Parsed::Run(a)) = parse(&p("some/dir/mix.v2.wav")) else { panic!() };
        assert_eq!(a.prefix, "mix.v2");
    }

    #[test]
    fn rejects_bad_input() {
        assert!(parse(&p("")).is_err());
        assert!(parse(&p("a b c")).is_err());
        assert!(parse(&p("a b --method nope")).is_err());
        assert!(parse(&p("a b --sources x")).is_err());
        assert!(parse(&p("a b --backend numpy")).is_err());
    }

    #[test]
    fn stft_config_follows_the_sample_rate() {
        assert_eq!(stft_config(16000).unwrap(), StftConfig { nfft: 8192, hop: 2048 });
        assert_eq!(stft_config(8000).unwrap(), StftConfig { nfft: 4096, hop: 1024 });
        assert_eq!(stft_config(48000).unwrap(), StftConfig { nfft: 32768, hop: 8192 });
    }
}
