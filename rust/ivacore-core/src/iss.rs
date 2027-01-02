//! Iterative source steering. Mirrors ivacore/iss.py, subband.py and band.py.
use crate::{Dims, C32};

const FLOOR: f32 = 1e-10;
const LANES: usize = 8;

/// Source model of the ISS sweeps and of AuxIVA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    /// Time-varying Gaussian: one variance per frame, shared by all bins.
    Tvg,
    /// Spherical Laplace.
    Laplace,
}

/// `freqs` identity matrices of size `m`: the filters that leave the input unchanged.
pub fn identity(freqs: usize, m: usize) -> Vec<C32> {
    let mut w = vec![C32::new(0.0, 0.0); freqs * m * m];
    for f in 0..freqs {
        for k in 0..m {
            w[f * m * m + k * m + k] = C32::new(1.0, 0.0);
        }
    }
    w
}

/// Demixed signal with separate real and imaginary planes, so that the loops vectorise.
struct Planes {
    re: Vec<f32>,
    im: Vec<f32>,
    d: Dims,
}

impl Planes {
    fn demix(w: &[C32], x: &[C32], d: Dims) -> Self {
        let (m, t) = (d.channels, d.frames);
        let mut re = vec![0.0; d.len()];
        let mut im = vec![0.0; d.len()];
        for f in 0..d.freqs {
            for k in 0..m {
                let o = (f * m + k) * t;
                for c in 0..m {
                    let a = w[(f * m + k) * m + c];
                    let row = &x[(f * m + c) * t..][..t];
                    for ((r, i), v) in re[o..o + t].iter_mut().zip(&mut im[o..o + t]).zip(row) {
                        *r += a.re * v.re - a.im * v.im;
                        *i += a.re * v.im + a.im * v.re;
                    }
                }
            }
        }
        Planes { re, im, d }
    }

    /// Add |y|^2 of output k, bin f, to r.
    fn add_power(&self, f: usize, k: usize, r: &mut [f32]) {
        let o = (f * self.d.channels + k) * self.d.frames;
        let re = &self.re[o..o + r.len()];
        let im = &self.im[o..o + r.len()];
        for ((r, a), b) in r.iter_mut().zip(re).zip(im) {
            *r += a * a + b * b;
        }
    }
}

/// Sum over frames of ph * y * conj(z) and ph * |z|^2.
fn correlate(ph: &[f32], yr: &[f32], yi: &[f32], zr: &[f32], zi: &[f32]) -> (f32, f32, f32) {
    let n = ph.len();
    let (yr, yi, zr, zi) = (&yr[..n], &yi[..n], &zr[..n], &zi[..n]);
    let mut a = [0.0f32; LANES];
    let mut b = [0.0f32; LANES];
    let mut c = [0.0f32; LANES];
    let whole = n - n % LANES;
    for s in (0..whole).step_by(LANES) {
        let p: &[f32; LANES] = ph[s..s + LANES].try_into().unwrap();
        let yr: &[f32; LANES] = yr[s..s + LANES].try_into().unwrap();
        let yi: &[f32; LANES] = yi[s..s + LANES].try_into().unwrap();
        let zr: &[f32; LANES] = zr[s..s + LANES].try_into().unwrap();
        let zi: &[f32; LANES] = zi[s..s + LANES].try_into().unwrap();
        for l in 0..LANES {
            a[l] += p[l] * (yr[l] * zr[l] + yi[l] * zi[l]);
            b[l] += p[l] * (yi[l] * zr[l] - yr[l] * zi[l]);
            c[l] += p[l] * (zr[l] * zr[l] + zi[l] * zi[l]);
        }
    }
    let (mut a, mut b, mut c): (f32, f32, f32) = (a.iter().sum(), b.iter().sum(), c.iter().sum());
    for j in whole..n {
        a += ph[j] * (yr[j] * zr[j] + yi[j] * zi[j]);
        b += ph[j] * (yi[j] * zr[j] - yr[j] * zi[j]);
        c += ph[j] * (zr[j] * zr[j] + zi[j] * zi[j]);
    }
    (a, b, c)
}

/// Rank-1 update of source k in bin f. `ph` is [output][frame], `n` the frame count per output.
#[allow(clippy::too_many_arguments)]
fn steer(
    w: &mut [C32],
    y: &mut Planes,
    f: usize,
    k: usize,
    ph: &[f32],
    n: &[f32],
    zr: &mut [f32],
    zi: &mut [f32],
    v: &mut [C32],
) {
    let (m, t) = (y.d.channels, y.d.frames);
    let base = f * m * t;
    zr.copy_from_slice(&y.re[base + k * t..][..t]);
    zi.copy_from_slice(&y.im[base + k * t..][..t]);
    let mut den_k = 0.0;
    for j in 0..m {
        let o = base + j * t;
        let (a, b, c) = correlate(&ph[j * t..][..t], &y.re[o..o + t], &y.im[o..o + t], zr, zi);
        let den = c / n[j];
        let scale = 1.0 / den.max(FLOOR);
        v[j] = C32::new(a / n[j] * scale, b / n[j] * scale);
        if j == k {
            den_k = den;
        }
    }
    v[k] = C32::new(1.0 - 1.0 / den_k.max(FLOOR).sqrt(), 0.0);
    if den_k <= FLOOR {
        return; // no energy in this bin: leave it unchanged
    }
    let row_k: Vec<C32> = w[(f * m + k) * m..][..m].to_vec();
    for j in 0..m {
        let o = base + j * t;
        let a = v[j];
        for (((r, i), zr), zi) in
            y.re[o..o + t].iter_mut().zip(&mut y.im[o..o + t]).zip(&*zr).zip(&*zi)
        {
            *r -= a.re * zr - a.im * zi;
            *i -= a.re * zi + a.im * zr;
        }
        for c in 0..m {
            w[(f * m + j) * m + c] -= a * row_k[c];
        }
    }
}

fn sounding_frames(x: &[C32], d: Dims) -> Vec<bool> {
    let mut p = vec![0.0f32; d.frames];
    for row in x.chunks_exact(d.frames) {
        for (p, v) in p.iter_mut().zip(row) {
            *p += v.norm_sqr();
        }
    }
    p.into_iter().map(|p| p > FLOOR).collect()
}

/// Scale each output to unit mean power over the frames with sound; returns the factors.
pub(crate) fn normalize_rows(
    w: &mut [C32],
    m: usize,
    freqs: usize,
    power: &[f64],
    count: usize,
) -> Vec<f32> {
    let mut factor = vec![1.0f32; m];
    if count == 0 {
        return factor;
    }
    for k in 0..m {
        let g = (power[k] / (count * freqs) as f64) as f32;
        if g > FLOOR {
            factor[k] = 1.0 / g.sqrt();
        }
    }
    for f in 0..freqs {
        for k in 0..m {
            for c in 0..m {
                w[(f * m + k) * m + c] *= factor[k];
            }
        }
    }
    factor
}

fn normalize(w: &mut [C32], y: &Planes, x: &[C32]) -> Vec<f32> {
    let d = y.d;
    let sounding = sounding_frames(x, d);
    let count = sounding.iter().filter(|&&s| s).count();
    let mut power = vec![0.0f64; d.channels];
    let mut r = vec![0.0f32; d.frames];
    for f in 0..d.freqs {
        for (k, p) in power.iter_mut().enumerate() {
            r.fill(0.0);
            y.add_power(f, k, &mut r);
            *p += r.iter().zip(&sounding).filter(|(_, &s)| s).map(|(&r, _)| r as f64).sum::<f64>();
        }
    }
    normalize_rows(w, d.channels, d.freqs, &power, count)
}

/// Weights of one output from the power `r` summed over `width` bins; returns the frame count.
fn weights(r: &[f32], width: usize, model: Model, skip_silent: bool, ph: &mut [f32]) -> f32 {
    let t = r.len();
    match model {
        Model::Tvg => {
            let mut active = 0usize;
            for (ph, &r) in ph.iter_mut().zip(r) {
                let on = r > FLOOR;
                active += on as usize;
                *ph = if on { width as f32 / r } else { 0.0 };
            }
            if skip_silent {
                active.max(1) as f32
            } else {
                t as f32
            }
        }
        Model::Laplace => {
            for (ph, &r) in ph.iter_mut().zip(r) {
                *ph = 0.5 / r.sqrt().max(FLOOR);
            }
            t as f32
        }
    }
}

/// One sweep with a variance shared by all bins. Returns the normalisation factor per output.
pub fn sweep(
    w: &mut [C32],
    x: &[C32],
    d: Dims,
    model: Model,
    skip_silent: bool,
    normalized: bool,
) -> Vec<f32> {
    let (m, t) = (d.channels, d.frames);
    let mut y = Planes::demix(w, x, d);
    let mut r = vec![0.0f32; t];
    let mut ph = vec![0.0f32; m * t];
    let mut n = vec![0.0f32; m];
    let (mut zr, mut zi) = (vec![0.0f32; t], vec![0.0f32; t]);
    let mut v = vec![C32::new(0.0, 0.0); m];
    for k in 0..m {
        for j in 0..m {
            r.fill(0.0);
            for f in 0..d.freqs {
                y.add_power(f, j, &mut r);
            }
            n[j] = weights(&r, d.freqs, model, skip_silent, &mut ph[j * t..][..t]);
        }
        for f in 0..d.freqs {
            steer(w, &mut y, f, k, &ph, &n, &mut zr, &mut zi, &mut v);
        }
    }
    if normalized {
        normalize(w, &y, x)
    } else {
        vec![1.0; m]
    }
}

/// First bin of every band for `n_bands` equal bands (mirrors numpy.linspace(...).astype(int)).
pub fn make_bands(freqs: usize, n_bands: usize) -> Vec<usize> {
    let n = n_bands.min(freqs);
    let step = freqs as f64 / n as f64;
    (0..n).map(|i| (i as f64 * step) as usize).collect()
}

/// One sweep with a time-varying variance per frequency band; `edges` are the first bins.
pub fn sweep_band(
    w: &mut [C32],
    x: &[C32],
    d: Dims,
    edges: &[usize],
    skip_silent: bool,
    normalized: bool,
) {
    let (m, t) = (d.channels, d.frames);
    let mut y = Planes::demix(w, x, d);
    let mut r = vec![0.0f32; t];
    let mut ph = vec![0.0f32; m * t];
    let mut n = vec![0.0f32; m];
    let (mut zr, mut zi) = (vec![0.0f32; t], vec![0.0f32; t]);
    let mut v = vec![C32::new(0.0, 0.0); m];
    for k in 0..m {
        for (b, &lo) in edges.iter().enumerate() {
            let hi = edges.get(b + 1).copied().unwrap_or(d.freqs);
            // updating one band does not change the power in another, so band by band is exact
            for j in 0..m {
                r.fill(0.0);
                for f in lo..hi {
                    y.add_power(f, j, &mut r);
                }
                n[j] = weights(&r, hi - lo, Model::Tvg, skip_silent, &mut ph[j * t..][..t]);
            }
            for f in lo..hi {
                steer(w, &mut y, f, k, &ph, &n, &mut zr, &mut zi, &mut v);
            }
        }
    }
    if normalized {
        normalize(w, &y, x);
    }
}

fn subband_starts(freqs: usize, th_w: usize, th_d: usize) -> (Vec<usize>, usize) {
    let width = (freqs / th_w).max(1);
    let shift = (width / th_d).max(1);
    let mut starts: Vec<usize> = (0..=freqs - width).step_by(shift).collect();
    if starts[starts.len() - 1] + width < freqs {
        starts.push(freqs - width);
    }
    (starts, width)
}

/// Subband splitting: overlapping subbands from high to low frequency, TVG-ISS in each.
pub fn subband_split(
    w: &mut [C32],
    x: &[C32],
    d: Dims,
    n_iter: usize,
    th_w: usize,
    th_d: usize,
    normalized: bool,
) {
    let m = d.channels;
    let (starts, width) = subband_starts(d.freqs, th_w, th_d);
    let sub = Dims { freqs: width, ..d };
    for &s in starts.iter().rev() {
        let xs = &x[s * m * d.frames..][..sub.len()];
        let ws = &mut w[s * m * m..][..width * m * m];
        let mut total = vec![1.0f64; m];
        for _ in 0..n_iter {
            let c = sweep(ws, xs, sub, Model::Tvg, true, normalized);
            for (total, c) in total.iter_mut().zip(c) {
                *total *= c as f64;
            }
        }
        // Undo the normalisation before handing over (see subband.py).
        for row in ws.chunks_exact_mut(m * m) {
            for k in 0..m {
                for c in 0..m {
                    row[k * m + c] /= total[k] as f32;
                }
            }
        }
    }
}

/// Band-TVG refinement; needs a TVG-type solution as the starting point.
pub fn band_refine(
    w: &mut [C32],
    x: &[C32],
    d: Dims,
    levels: &[usize],
    n_iter: usize,
    normalized: bool,
) {
    for &bands in levels {
        let edges = make_bands(d.freqs, bands);
        for _ in 0..n_iter {
            sweep_band(w, x, d, &edges, true, normalized);
        }
    }
}
