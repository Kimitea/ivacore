//! Batch estimation. Mirrors bandiva/separate.py.
use crate::ip::solve;
use crate::iss::{band_refine, identity, subband_split, sweep, Model};
use crate::stft::{Stft, StftConfig};
use crate::{ip, Dims, Error, C32, C64};

const MIN_FRAMES: usize = 4;
const LEVELS: [usize; 3] = [16, 64, 256];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    SsBandTvg,
    SsBandTvgFast,
    SsTvg,
    TvgIss,
    LaplaceIss,
    AuxIva,
}

impl std::str::FromStr for Method {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Error> {
        Ok(match s {
            "ss-band-tvg" => Method::SsBandTvg,
            "ss-band-tvg-fast" => Method::SsBandTvgFast,
            "ss-tvg" => Method::SsTvg,
            "tvg-iss" => Method::TvgIss,
            "laplace-iss" => Method::LaplaceIss,
            "auxiva" => Method::AuxIva,
            _ => return Err(Error("unknown method")),
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EstimateOptions {
    pub method: Method,
    /// Sweeps of the main stage; None for the default of the method.
    pub n_iter: Option<usize>,
    /// Rescale the outputs after every iteration (numerical safety only).
    pub normalize: bool,
}

impl Default for EstimateOptions {
    fn default() -> Self {
        EstimateOptions { method: Method::SsBandTvg, n_iter: None, normalize: true }
    }
}

fn run(x: &[C32], d: Dims, w: Option<Vec<C32>>, o: EstimateOptions) -> Vec<C32> {
    let cold = w.is_none();
    let mut w = w.unwrap_or_else(|| identity(d.freqs, d.channels));
    let norm = o.normalize;
    let sweeps = |w: &mut Vec<C32>, n: usize, model| {
        for _ in 0..n {
            sweep(w, x, d, model, true, norm);
        }
    };
    match o.method {
        Method::SsBandTvg | Method::SsBandTvgFast => {
            if cold {
                let (n, th_d) = if o.method == Method::SsBandTvgFast { (6, 2) } else { (20, 4) };
                subband_split(&mut w, x, d, o.n_iter.unwrap_or(n), 4, th_d, norm);
            } else {
                sweeps(&mut w, o.n_iter.unwrap_or(5), Model::Tvg);
            }
            band_refine(&mut w, x, d, &LEVELS, if cold { 3 } else { 2 }, norm);
        }
        Method::SsTvg => {
            if cold {
                subband_split(&mut w, x, d, o.n_iter.unwrap_or(20), 4, 2, norm);
            } else {
                sweeps(&mut w, o.n_iter.unwrap_or(20), Model::Tvg);
            }
        }
        Method::TvgIss | Method::LaplaceIss => {
            let model = if o.method == Method::TvgIss { Model::Tvg } else { Model::Laplace };
            sweeps(&mut w, o.n_iter.unwrap_or(if cold { 160 } else { 20 }), model);
        }
        Method::AuxIva => {
            let xd: Vec<C64> = x.iter().map(|v| C64::new(v.re as f64, v.im as f64)).collect();
            let mut wd: Vec<C64> = w.iter().map(|v| C64::new(v.re as f64, v.im as f64)).collect();
            let n = o.n_iter.unwrap_or(if cold { 100 } else { 20 });
            ip::auxiva_ip(&mut wd, &xd, d, n, Model::Laplace, norm);
            w = wd.iter().map(|v| C32::new(v.re as f32, v.im as f32)).collect();
        }
    }
    w
}

/// Demixing filters `[freq][m][m]` of an m-channel STFT (m >= 2 sources). `w0` warm-starts from an earlier result.
pub fn estimate(
    x: &[C64],
    d: Dims,
    w0: Option<&[C32]>,
    o: EstimateOptions,
) -> Result<Vec<C32>, Error> {
    let m = d.channels;
    if m < 2 || d.frames < 1 || d.freqs < 1 || x.len() != d.len() {
        return Err(Error("X must have shape (freqs, channels, frames) with at least 2 channels"));
    }
    if w0.is_some_and(|w| w.len() != d.freqs * m * m) {
        return Err(Error("W0 must have shape (freqs, channels, channels)"));
    }
    if x.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
        return Err(Error("X contains NaN or infinity"));
    }
    let mut power = vec![0.0f64; d.frames];
    for row in x.chunks_exact(d.frames) {
        for (p, v) in power.iter_mut().zip(row) {
            *p += v.norm_sqr();
        }
    }
    let per_frame = (d.freqs * d.channels) as f64;
    power.iter_mut().for_each(|p| *p /= per_frame);
    let mean = power.iter().sum::<f64>() / d.frames as f64;
    let scale = mean.sqrt();
    // with only a few frames that contain sound, an m x m filter is not determined
    if scale == 0.0 || power.iter().filter(|&&p| p > 1e-10 * mean).count() < MIN_FRAMES.max(2 * m) {
        return Ok(w0.map_or_else(|| identity(d.freqs, m), <[C32]>::to_vec));
    }
    let xn: Vec<C32> =
        x.iter().map(|v| C32::new((v.re / scale) as f32, (v.im / scale) as f32)).collect();
    let s = scale as f32;
    let w = w0.map(|w| w.iter().map(|v| v * s).collect());
    let mut w = run(&xn, d, w, o);
    w.iter_mut().for_each(|v| *v /= s);
    Ok(w)
}

/// Gains `[freq][output]` that bring the outputs of `w` back to microphone 0 over `x`
/// (mirrors output_gains in separate.py: joint least squares, or one output at a time).
pub fn output_gains(w: &[C32], x: &[C64], d: Dims, per_output: bool) -> Vec<C64> {
    let (m, t) = (d.channels, d.frames);
    let lam = 1e-12 * x.iter().map(|v| v.norm_sqr()).sum::<f64>() / d.freqs as f64 + 1e-30;
    let zero = C64::new(0.0, 0.0);
    let mut gains = Vec::with_capacity(d.freqs * m);
    let mut cov = vec![zero; m * m];
    let mut wc = vec![zero; m * m];
    let mut g = vec![zero; m * m];
    let mut b = vec![zero; m];
    let mut scale = vec![0.0; m];
    for f in 0..d.freqs {
        let xf = &x[f * m * t..][..m * t];
        let row = |k: usize| &w[(f * m + k) * m..][..m];
        for i in 0..m {
            for j in 0..m {
                let (a, c) = (&xf[i * t..][..t], &xf[j * t..][..t]);
                cov[i * m + j] = a.iter().zip(c).map(|(a, c)| a * c.conj()).sum();
            }
            cov[i * m + i] += lam;
        }
        for k in 0..m {
            for j in 0..m {
                wc[k * m + j] = (0..m).map(|i| wide(row(k)[i]) * cov[i * m + j]).sum();
            }
            b[k] = (0..m).map(|i| cov[i] * wide(row(k)[i]).conj()).sum();
        }
        for k in 0..m {
            for l in 0..m {
                g[k * m + l] = (0..m).map(|j| wc[k * m + j] * wide(row(l)[j]).conj()).sum();
            }
            let power = g[k * m + k].re;
            scale[k] = if power > 0.0 { power.sqrt() } else { 1.0 };
        }
        if per_output {
            gains.extend((0..m).map(|k| b[k] / (scale[k] * scale[k])));
            continue;
        }
        // solve a g = b on outputs of unit power; g is Hermitian, so g^T = conj(g)
        let mut a: Vec<C64> =
            (0..m * m).map(|i| g[i].conj() / (scale[i / m] * scale[i % m])).collect();
        for k in 0..m {
            a[k * m + k] += 1e-10;
            b[k] /= scale[k];
        }
        solve(&mut a, &mut b, m);
        gains.extend((0..m).map(|k| b[k] / scale[k]));
    }
    gains
}

/// Source images `gain * (w x)`, `[freq][output][frame]`.
pub fn apply_gains(w: &[C32], x: &[C64], d: Dims, gains: &[C64]) -> Vec<C64> {
    let (m, t) = (d.channels, d.frames);
    let mut y = vec![C64::new(0.0, 0.0); d.len()];
    for f in 0..d.freqs {
        let xf = &x[f * m * t..][..m * t];
        for k in 0..m {
            let out = &mut y[(f * m + k) * t..][..t];
            demix_row(&w[(f * m + k) * m..][..m], xf, out);
            out.iter_mut().for_each(|v| *v *= gains[f * m + k]);
        }
    }
    y
}

fn wide(v: C32) -> C64 {
    C64::new(v.re as f64, v.im as f64)
}

/// One output of one bin: `row . x`, with `x` as `[channel][frame]`.
fn demix_row(row: &[C32], x: &[C64], y: &mut [C64]) {
    y.fill(C64::new(0.0, 0.0));
    for (&a, x) in row.iter().zip(x.chunks_exact(y.len())) {
        let a = wide(a);
        for (y, x) in y.iter_mut().zip(x) {
            *y += a * x;
        }
    }
}

/// Images of the outputs at microphone 0, with gains fitted on `x`.
pub fn project_back(w: &[C32], x: &[C64], d: Dims, per_output: bool) -> Vec<C64> {
    apply_gains(w, x, d, &output_gains(w, x, d, per_output))
}

/// Waveform in, source images at microphone 0 out. `x` and the result are `[sample][channel]`.
pub fn separate(
    x: &[f64],
    channels: usize,
    config: StftConfig,
    o: EstimateOptions,
) -> Result<Vec<f64>, Error> {
    if channels < 2 || x.is_empty() || !x.len().is_multiple_of(channels) {
        return Err(Error("x must have shape (samples, channels) with at least 2 channels"));
    }
    let n = x.len() / channels;
    let stft = Stft::new(config);
    let (spec, d) = stft.forward(x, channels);
    let w = estimate(&spec, d, None, o)?;
    let y = project_back(&w, &spec, d, false);
    let mut out = stft.inverse(&y, d);
    out.truncate(n * channels);
    Ok(out)
}
