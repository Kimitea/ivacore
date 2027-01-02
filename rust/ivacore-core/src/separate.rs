//! Batch estimation. Mirrors ivacore/separate.py.
use crate::ip::solve;
use crate::iss::{band_refine, identity, subband_split, sweep, Model};
use crate::noise::select_outputs;
use crate::stft::{Stft, StftConfig};
use crate::subspace::subspace;
use crate::{ip, Dims, Error, C32, C64};

const MIN_FRAMES: usize = 4;
const LEVELS: [usize; 3] = [16, 64, 256];

/// Estimation method; `"ss-band-tvg"` and the other Python names parse into it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// `ss-band-tvg` (default): subband splitting, then band-wise refinement.
    SsBandTvg,
    /// `ss-band-tvg-fast`: the same with fewer subband sweeps.
    SsBandTvgFast,
    /// `tvg-band`: TVG-ISS, then band-wise refinement.
    TvgBand,
    /// `ss-tvg`: subband splitting with TVG-ISS.
    SsTvg,
    /// `tvg-iss`: ISS with the time-varying Gaussian model.
    TvgIss,
    /// `laplace-iss`: ISS with the Laplace model.
    LaplaceIss,
    /// `auxiva`: AuxIVA with iterative projection.
    AuxIva,
}

impl std::str::FromStr for Method {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Error> {
        Ok(match s {
            "ss-band-tvg" => Method::SsBandTvg,
            "ss-band-tvg-fast" => Method::SsBandTvgFast,
            "tvg-band" => Method::TvgBand,
            "ss-tvg" => Method::SsTvg,
            "tvg-iss" => Method::TvgIss,
            "laplace-iss" => Method::LaplaceIss,
            "auxiva" => Method::AuxIva,
            _ => return Err(Error("unknown method")),
        })
    }
}

/// Options of [`estimate`] and [`separate`].
#[derive(Clone, Copy, Debug)]
pub struct EstimateOptions {
    /// Estimation method.
    pub method: Method,
    /// Sweeps of the main stage; None for the default of the method.
    pub n_iter: Option<usize>,
    /// Rescale the outputs after every iteration (numerical safety only).
    pub normalize: bool,
    /// Number of sources; None for one per channel. Fewer than the channels: each bin is first
    /// reduced to its principal subspace, and the filters are `[freq][sources][channels]`.
    pub sources: Option<usize>,
}

impl Default for EstimateOptions {
    fn default() -> Self {
        EstimateOptions { method: Method::SsBandTvg, n_iter: None, normalize: true, sources: None }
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
        Method::TvgBand => {
            sweeps(&mut w, o.n_iter.unwrap_or(if cold { 160 } else { 5 }), Model::Tvg);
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
    let k = o.sources.unwrap_or(m);
    if k < 2 || k > m {
        return Err(Error("n_src must be between 2 and the number of channels"));
    }
    if w0.is_some_and(|w| w.len() != d.freqs * k * m) {
        return Err(Error("W0 must have shape (freqs, sources, channels)"));
    }
    if x.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
        return Err(Error("X contains NaN or infinity"));
    }
    if k < m {
        let (z, a, b) = subspace(x, d, k);
        let narrow = |v: C64| C32::new(v.re as f32, v.im as f32);
        // [freq][rows][n] times [freq][n][cols]
        let product = |l: &[C32], r: &[C64], rows: usize, n: usize, cols: usize| -> Vec<C32> {
            let mut out = Vec::with_capacity(d.freqs * rows * cols);
            for (l, r) in l.chunks_exact(rows * n).zip(r.chunks_exact(n * cols)) {
                for i in 0..rows {
                    for j in 0..cols {
                        let v = (0..n).map(|h| wide(l[i * n + h]) * r[h * cols + j]).sum();
                        out.push(narrow(v));
                    }
                }
            }
            out
        };
        let w0 = w0.map(|w| product(w, &b, k, m, k));
        let square = Dims { channels: k, ..d };
        let options = EstimateOptions { sources: None, ..o };
        let w = estimate(&z, square, w0.as_deref(), options)?;
        return Ok(product(&w, &a, k, k, m));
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
    let n = w.len() / (d.freqs * m); // number of outputs
    let lam = 1e-12 * x.iter().map(|v| v.norm_sqr()).sum::<f64>() / d.freqs as f64 + 1e-30;
    let zero = C64::new(0.0, 0.0);
    let mut gains = Vec::with_capacity(d.freqs * n);
    let mut cov = vec![zero; m * m];
    let mut wc = vec![zero; n * m];
    let mut g = vec![zero; n * n];
    let mut b = vec![zero; n];
    let mut scale = vec![0.0; n];
    for f in 0..d.freqs {
        let xf = &x[f * m * t..][..m * t];
        let row = |k: usize| &w[(f * n + k) * m..][..m];
        for i in 0..m {
            for j in 0..m {
                let (a, c) = (&xf[i * t..][..t], &xf[j * t..][..t]);
                cov[i * m + j] = a.iter().zip(c).map(|(a, c)| a * c.conj()).sum();
            }
            cov[i * m + i] += lam;
        }
        for k in 0..n {
            for j in 0..m {
                wc[k * m + j] = (0..m).map(|i| wide(row(k)[i]) * cov[i * m + j]).sum();
            }
            b[k] = (0..m).map(|i| cov[i] * wide(row(k)[i]).conj()).sum();
        }
        for k in 0..n {
            for l in 0..n {
                g[k * n + l] = (0..m).map(|j| wc[k * m + j] * wide(row(l)[j]).conj()).sum();
            }
            let power = g[k * n + k].re;
            scale[k] = if power > 0.0 { power.sqrt() } else { 1.0 };
        }
        if per_output {
            gains.extend((0..n).map(|k| b[k] / (scale[k] * scale[k])));
            continue;
        }
        // solve a g = b on outputs of unit power; g is Hermitian, so g^T = conj(g)
        let mut a: Vec<C64> =
            (0..n * n).map(|i| g[i].conj() / (scale[i / n] * scale[i % n])).collect();
        for k in 0..n {
            a[k * n + k] += 1e-10;
            b[k] /= scale[k];
        }
        solve(&mut a, &mut b, n);
        gains.extend((0..n).map(|k| b[k] / scale[k]));
    }
    gains
}

/// Source images `gain * (w x)`, `[freq][output][frame]`.
pub fn apply_gains(w: &[C32], x: &[C64], d: Dims, gains: &[C64]) -> Vec<C64> {
    let (m, t) = (d.channels, d.frames);
    let n = w.len() / (d.freqs * m);
    let mut y = vec![C64::new(0.0, 0.0); d.freqs * n * t];
    for f in 0..d.freqs {
        let xf = &x[f * m * t..][..m * t];
        for k in 0..n {
            let out = &mut y[(f * n + k) * t..][..t];
            demix_row(&w[(f * n + k) * m..][..m], xf, out);
            out.iter_mut().for_each(|v| *v *= gains[f * n + k]);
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
    separate_dropping(x, channels, config, o, 0)
}

/// [`separate`] that estimates `n_noise` more outputs than sources and drops the ones that look
/// least like speech (`select_outputs`); needs `sources + n_noise <= channels`.
pub fn separate_dropping(
    x: &[f64],
    channels: usize,
    config: StftConfig,
    o: EstimateOptions,
    n_noise: usize,
) -> Result<Vec<f64>, Error> {
    if channels < 2 || x.is_empty() || !x.len().is_multiple_of(channels) {
        return Err(Error("x must have shape (samples, channels) with at least 2 channels"));
    }
    let n = x.len() / channels;
    let stft = Stft::new(config);
    let (spec, d) = stft.forward(x, channels);
    let outputs = o.sources.unwrap_or(channels);
    let w = if n_noise == 0 {
        estimate(&spec, d, None, o)?
    } else {
        if outputs + n_noise > channels {
            return Err(Error("n_noise must be between 0 and channels - n_src"));
        }
        let all =
            estimate(&spec, d, None, EstimateOptions { sources: Some(outputs + n_noise), ..o })?;
        select_outputs(&all, &spec, d, outputs)
    };
    let y = project_back(&w, &spec, d, false);
    let mut out = stft.inverse(&y, Dims { channels: outputs, ..d });
    out.truncate(n * outputs);
    Ok(out)
}

/// [`separate`] for an unknown number of sources: estimates `o.sources` (default `min(channels, 6)`)
/// outputs and keeps those that look like sources (see `source_outputs`). Returns the waveform
/// `[sample][kept]` and the number of kept outputs.
pub fn separate_counting(
    x: &[f64],
    channels: usize,
    config: StftConfig,
    o: EstimateOptions,
) -> Result<(Vec<f64>, usize), Error> {
    if channels < 2 || x.is_empty() || !x.len().is_multiple_of(channels) {
        return Err(Error("x must have shape (samples, channels) with at least 2 channels"));
    }
    let n = x.len() / channels;
    let stft = Stft::new(config);
    let (spec, d) = stft.forward(x, channels);
    let k0 = o.sources.unwrap_or(channels.min(crate::MAX_OUTPUTS));
    let all = estimate(&spec, d, None, EstimateOptions { sources: Some(k0), ..o })?;
    let (w, kept) = crate::drop_weak_outputs(&all, &spec, d, crate::CountOptions::default());
    let y = project_back(&w, &spec, d, false);
    let mut out = stft.inverse(&y, Dims { channels: kept, ..d });
    out.truncate(n * kept);
    Ok((out, kept))
}
