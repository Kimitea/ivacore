//! Batch estimation. Mirrors bandiva/separate.py.
use crate::iss::{band_refine, identity, subband_split, sweep, Model};
use crate::stft::{Stft, StftConfig};
use crate::{ip, Dims, Error, C32, C64};

const MIN_FRAMES: usize = 4;
const LEVELS: [usize; 3] = [16, 64, 256];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    SsBandTvg,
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
        Method::SsBandTvg => {
            if cold {
                subband_split(&mut w, x, d, o.n_iter.unwrap_or(6), 4, 2, norm);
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

/// Demixing filters `[freq][2][2]` of a 2-channel STFT. `w0` warm-starts from an earlier result.
pub fn estimate(
    x: &[C64],
    d: Dims,
    w0: Option<&[C32]>,
    o: EstimateOptions,
) -> Result<Vec<C32>, Error> {
    if d.channels != 2 || d.frames < 1 || d.freqs < 1 || x.len() != d.len() {
        return Err(Error("X must have shape (freqs, 2, frames); only 2 channels are supported"));
    }
    if w0.is_some_and(|w| w.len() != d.freqs * 4) {
        return Err(Error("W0 must have shape (freqs, 2, 2)"));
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
    // with only a few frames that contain sound, a 2x2 filter is not determined
    if scale == 0.0 || power.iter().filter(|&&p| p > 1e-10 * mean).count() < MIN_FRAMES {
        return Ok(w0.map_or_else(|| identity(d.freqs, 2), <[C32]>::to_vec));
    }
    let xn: Vec<C32> =
        x.iter().map(|v| C32::new((v.re / scale) as f32, (v.im / scale) as f32)).collect();
    let s = scale as f32;
    let w = w0.map(|w| w.iter().map(|v| v * s).collect());
    let mut w = run(&xn, d, w, o);
    w.iter_mut().for_each(|v| *v /= s);
    Ok(w)
}

/// Images of the two outputs at microphone 0.
pub fn project_back(w: &[C32], x: &[C64], d: Dims) -> Vec<C64> {
    let t = d.frames;
    let mut y = vec![C64::new(0.0, 0.0); d.len()];
    for f in 0..d.freqs {
        let c = |i: usize| C64::new(w[f * 4 + i].re as f64, w[f * 4 + i].im as f64);
        let (a, b, cc, dd) = (c(0), c(1), c(2), c(3));
        let det = a * dd - b * cc;
        let size = a.norm_sqr() + b.norm_sqr() + cc.norm_sqr() + dd.norm_sqr();
        let x0 = &x[f * 2 * t..][..t];
        let x1 = &x[f * 2 * t + t..][..t];
        let (y0, y1) = y[f * 2 * t..][..2 * t].split_at_mut(t);
        if det.norm() > 1e-10 * size {
            let (g0, g1) = (dd / det, -b / det); // first row of inv(W)
            for j in 0..t {
                y0[j] = g0 * (a * x0[j] + b * x1[j]);
                y1[j] = g1 * (cc * x0[j] + dd * x1[j]);
            }
        } else {
            // singular bin: share microphone 0 equally
            for j in 0..t {
                y0[j] = 0.5 * x0[j];
                y1[j] = 0.5 * x0[j];
            }
        }
    }
    y
}

/// Waveform in, source images at microphone 0 out. `x` and the result are `[sample][2]`.
pub fn separate(x: &[f64], config: StftConfig, o: EstimateOptions) -> Result<Vec<f64>, Error> {
    if x.is_empty() || !x.len().is_multiple_of(2) {
        return Err(Error("x must have shape (samples, 2)"));
    }
    let n = x.len() / 2;
    let stft = Stft::new(config);
    let (spec, d) = stft.forward(x, 2);
    let w = estimate(&spec, d, None, o)?;
    let y = project_back(&w, &spec, d);
    let mut out = stft.inverse(&y, d);
    out.truncate(n * 2);
    Ok(out)
}
