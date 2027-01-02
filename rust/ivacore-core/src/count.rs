//! Estimating how many sources there are: separate into more outputs than needed, then drop the
//! outputs that are weak, copies of a stronger one, or a steady noise. Mirrors ivacore/count.py.
use crate::{project_back, Dims, C32, C64};

/// At most this many outputs are estimated (more cost time and do not help).
pub const MAX_OUTPUTS: usize = 6;
/// Default of [`CountOptions::level_db`].
pub const LEVEL_DB: f64 = -8.0;
/// Default of [`CountOptions::corr_max`].
pub const CORR_MAX: f64 = 0.3;
/// Default of [`CountOptions::kurt_gate`].
pub const KURT_GATE: f64 = 0.5;

/// Thresholds of [`source_outputs`].
#[derive(Clone, Copy, Debug)]
pub struct CountOptions {
    /// Outputs more than `-level_db` dB weaker than the strongest are dropped.
    pub level_db: f64,
    /// Outputs whose power envelope correlates this much or more with a stronger one are dropped.
    pub corr_max: f64,
    /// 0 turns the steady-noise test off.
    pub kurt_gate: f64,
}

impl Default for CountOptions {
    fn default() -> Self {
        Self { level_db: LEVEL_DB, corr_max: CORR_MAX, kurt_gate: KURT_GATE }
    }
}

/// Indices (increasing) of the outputs of `w` (`[freq][n][channel]`) over `x` that look like sources.
/// An output is dropped when it is more than `-level_db` dB weaker than the strongest, when the power
/// envelope over time correlates with a stronger output by `corr_max` or more (a copy), or, if two or
/// more are left, when the least peaky of them has a kurtosis below `kurt_gate` times the mean of the
/// others (a steady noise source). The strongest output is always kept.
pub fn source_outputs(w: &[C32], x: &[C64], d: Dims, o: CountOptions) -> Vec<usize> {
    let (nf, t) = (d.freqs, d.frames);
    let n = w.len() / (nf * d.channels);
    let z = project_back(w, x, d, false); // [freq][n][frame]
    let amp = |f: usize, k: usize| z[(f * n + k) * t..][..t].iter().map(|v| v.norm_sqr());
    let mut en = vec![0.0f64; n];
    for f in 0..nf {
        for (k, e) in en.iter_mut().enumerate() {
            *e += amp(f, k).sum::<f64>();
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| en[j].total_cmp(&en[i]).then(i.cmp(&j)));
    let mut num = vec![0.0f64; n * n];
    let mut kurt = vec![0.0f64; n];
    let mut total = 0.0;
    let mut weights = vec![0.0f64; nf];
    for (f, wf) in weights.iter_mut().enumerate() {
        *wf = (0..n).map(|k| amp(f, k).sum::<f64>()).sum();
        total += *wf;
    }
    let mut corr = vec![0.0f64; n * n];
    let mut a = vec![vec![0.0f64; t]; n];
    for (f, &weight) in weights.iter().enumerate() {
        for (i, &k) in order.iter().enumerate() {
            let p: Vec<f64> = amp(f, k).collect();
            let mean = p.iter().sum::<f64>() / t as f64;
            kurt[i] += p.iter().map(|p| p * p).sum::<f64>() / t as f64 / (mean * mean).max(1e-30);
            let r: Vec<f64> = p.iter().map(|p| p.sqrt()).collect();
            let rm = r.iter().sum::<f64>() / t as f64;
            a[i] = r.iter().map(|v| v - rm).collect();
        }
        for i in 0..n {
            for j in 0..=i {
                num[i * n + j] = a[i].iter().zip(&a[j]).map(|(u, v)| u * v).sum();
            }
        }
        let wgt = weight / total.max(1e-30);
        for i in 0..n {
            let di = num[i * n + i].max(1e-30).sqrt();
            for j in 0..i {
                let dj = num[j * n + j].max(1e-30).sqrt();
                corr[i * n + j] += wgt * num[i * n + j] / (di * dj);
            }
        }
    }
    kurt.iter_mut().for_each(|k| *k /= nf as f64);
    let top = en[order[0]].max(1e-30);
    let level = |i: usize| 10.0 * (en[order[i]] / top).max(1e-12).log10();
    let mut keep: Vec<usize> = (0..n)
        .filter(|&i| {
            i == 0
                || (level(i) > o.level_db
                    && (0..i).map(|j| corr[i * n + j]).fold(f64::NEG_INFINITY, f64::max)
                        < o.corr_max)
        })
        .collect();
    if o.kurt_gate > 0.0 && keep.len() >= 2 {
        let lo = (0..keep.len()).min_by(|&p, &q| kurt[keep[p]].total_cmp(&kurt[keep[q]])).unwrap();
        let rest: f64 = (0..keep.len()).filter(|&p| p != lo).map(|p| kurt[keep[p]]).sum::<f64>()
            / (keep.len() - 1) as f64;
        if kurt[keep[lo]] < o.kurt_gate * rest {
            keep.remove(lo);
        }
    }
    let mut out: Vec<usize> = keep.into_iter().map(|i| order[i]).collect();
    out.sort_unstable();
    out
}

/// `w` without the rows that [`source_outputs`] drops: `([freq][kept][channel], kept)`.
pub fn drop_weak_outputs(w: &[C32], x: &[C64], d: Dims, o: CountOptions) -> (Vec<C32>, usize) {
    let m = d.channels;
    let n = w.len() / (d.freqs * m);
    let keep = source_outputs(w, x, d, o);
    let mut out = Vec::with_capacity(d.freqs * keep.len() * m);
    for f in 0..d.freqs {
        for &k in &keep {
            out.extend_from_slice(&w[(f * n + k) * m..][..m]);
        }
    }
    (out, keep.len())
}
