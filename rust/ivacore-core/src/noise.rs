//! Noise floor and SNR of a multichannel STFT. Mirrors `ivacore/noise.py`.
use crate::noise_table::{CAL, MAX_CHANNELS, MAX_GROUP};
use crate::subspace::eigen;
use crate::{Dims, Error, C64};

const HALF: usize = 20;
const STABILITY: f64 = 0.7;
const PROMINENCE_DB: f64 = 8.0;

/// Result of [`estimate_noise`].
#[derive(Clone, Debug)]
pub struct NoiseEstimate {
    /// Noise power per channel and bin, `[freq]`.
    pub sigma2: Vec<f64>,
    /// `10 log10((P - noise) / noise)`, with `P` the mean `|X|^2` over everything.
    pub snr_db: f64,
    /// Bins that hold a steady narrow-band component (mains hum and the like).
    pub tone_bins: usize,
    /// Share of the long-term power spectrum in those bins.
    pub tone_fraction: f64,
}

/// Frames per block of the noise estimate: `max(12, 3 * channels)`. [`estimate_noise`] needs at
/// least two blocks.
pub fn block_length(channels: usize) -> usize {
    12.max(3 * channels)
}

fn groups(n_blocks: usize) -> Vec<usize> {
    let n = n_blocks.div_ceil(MAX_GROUP);
    (0..n).map(|i| n_blocks / n + usize::from(i < n_blocks % n)).collect()
}

fn sorted(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(f64::total_cmp);
    v
}

/// np.median
fn median(v: &[f64]) -> f64 {
    let s = sorted(v.to_vec());
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

/// np.percentile(v, q) with linear interpolation
fn percentile(v: &[f64], q: f64) -> f64 {
    let s = sorted(v.to_vec());
    let pos = q / 100.0 * (s.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(s.len() - 1);
    s[lo] + (s[hi] - s[lo]) * (pos - lo as f64)
}

/// `x` is `[freq][channel][frame]`; needs 2..=16 channels and two blocks of frames.
pub fn estimate_noise(x: &[C64], d: Dims) -> Result<NoiseEstimate, Error> {
    let (m, t, nf) = (d.channels, d.frames, d.freqs);
    if m < 2 || nf < 1 || x.len() != d.len() {
        return Err(Error("X must have shape (freqs, channels, frames) with at least 2 channels"));
    }
    if m > MAX_CHANNELS {
        return Err(Error("noise estimation supports at most 16 channels"));
    }
    let b = block_length(m);
    if t < 2 * b {
        return Err(Error(
            "noise estimation needs at least two blocks of max(12, 3 * channels) frames",
        ));
    }
    if x.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
        return Err(Error("X contains NaN or infinity"));
    }
    let nb = t / b;
    let sizes = groups(nb);
    let zero = C64::new(0.0, 0.0);
    let mut sigma2 = vec![0.0f64; nf];
    let mut cov = vec![zero; m * m];
    for (f, s2) in sigma2.iter_mut().enumerate() {
        let xf = &x[f * m * t..][..m * t];
        let lam: Vec<f64> = (0..nb)
            .map(|blk| {
                for i in 0..m {
                    for j in 0..m {
                        let (u, w) = (&xf[i * t + blk * b..][..b], &xf[j * t + blk * b..][..b]);
                        cov[i * m + j] =
                            u.iter().zip(w).map(|(u, w)| u * w.conj()).sum::<C64>() / b as f64;
                    }
                }
                eigen(&mut cov, m).1.into_iter().fold(f64::INFINITY, f64::min)
            })
            .collect();
        let mut start = 0;
        for &g in &sizes {
            let low = lam[start..start + g].iter().cloned().fold(f64::INFINITY, f64::min);
            *s2 += low * CAL[m - 2][g - 1];
            start += g;
        }
        *s2 /= sizes.len() as f64;
    }
    let total = x.iter().map(|v| v.norm_sqr()).sum::<f64>() / x.len() as f64;
    let noise = sigma2.iter().sum::<f64>() / nf as f64;
    let snr_db = 10.0 * ((total - noise).max(1e-12 * total) / noise.max(1e-300)).log10();
    let (tone_bins, tone_fraction) = tone_bins(x, d);
    Ok(NoiseEstimate { sigma2, snr_db, tone_bins, tone_fraction })
}

fn tone_bins(x: &[C64], d: Dims) -> (usize, f64) {
    let (m, t, nf) = (d.channels, d.frames, d.freqs);
    let mut med = vec![0.0; nf];
    let mut stable = vec![false; nf];
    for f in 0..nf {
        let mut p = vec![0.0f64; t];
        for row in x[f * m * t..][..m * t].chunks_exact(t) {
            for (p, v) in p.iter_mut().zip(row) {
                *p += v.norm_sqr();
            }
        }
        p.iter_mut().for_each(|p| *p /= m as f64);
        med[f] = median(&p);
        stable[f] = percentile(&p, 10.0) / med[f].max(1e-30) > STABILITY;
    }
    let (mut count, mut held, total) = (0usize, 0.0, med.iter().sum::<f64>());
    for f in 0..nf {
        if !stable[f] {
            continue;
        }
        let window: Vec<f64> =
            (0..2 * HALF + 1).map(|i| med[(f + i).saturating_sub(HALF).min(nf - 1)]).collect();
        let nbr = sorted(window)[HALF];
        if med[f] / nbr.max(1e-30) > 10f64.powf(PROMINENCE_DB / 10.0) {
            count += 1;
            held += med[f];
        }
    }
    (count, if total > 0.0 { held / total } else { 0.0 })
}

/// Keeps the `keep` outputs of `w` (`[freq][n_out][channel]`) that look most like sources and drops
/// the others as noise. A speech output has a bursty power over time, a noise output a steady one,
/// so the outputs are ranked by the mean over bins and frames of P^2 / mean_t(P)^2 (P = |w x|^2).
/// Mirrors `select_outputs` in ivacore/noise.py. Returns `[freq][keep][channel]` in the order of `w`.
pub fn select_outputs(w: &[crate::C32], x: &[C64], d: Dims, keep: usize) -> Vec<crate::C32> {
    let (m, t, nf) = (d.channels, d.frames, d.freqs);
    let n = w.len() / (nf * m);
    let mut kurt = vec![0.0f64; n];
    let mut p = vec![0.0f64; t];
    for f in 0..nf {
        for (k, kk) in kurt.iter_mut().enumerate() {
            let wk = &w[(f * n + k) * m..][..m];
            for (ti, p) in p.iter_mut().enumerate() {
                let y: C64 = (0..m)
                    .map(|c| C64::new(wk[c].re as f64, wk[c].im as f64) * x[(f * m + c) * t + ti])
                    .sum();
                *p = y.norm_sqr();
            }
            let mean = p.iter().sum::<f64>() / t as f64;
            *kk += p.iter().map(|p| p * p).sum::<f64>() / (mean * mean).max(1e-30);
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| kurt[j].total_cmp(&kurt[i]).then(i.cmp(&j)));
    let mut chosen = order[..keep].to_vec();
    chosen.sort_unstable();
    let mut out = Vec::with_capacity(nf * keep * m);
    for f in 0..nf {
        for &k in &chosen {
            out.extend_from_slice(&w[(f * n + k) * m..][..m]);
        }
    }
    out
}
