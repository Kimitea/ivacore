//! Plain AuxIVA with iterative projection, in double precision. Mirrors ivacore/auxiva_ip.py.
use crate::iss::Model;
use crate::{Dims, C64};

/// Solve a x = b (a: n x n, row-major) by Gaussian elimination with partial pivoting.
pub(crate) fn solve(a: &mut [C64], b: &mut [C64], n: usize) {
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| a[i * n + col].norm_sqr().total_cmp(&a[j * n + col].norm_sqr()))
            .unwrap();
        if pivot != col {
            for c in 0..n {
                a.swap(pivot * n + c, col * n + c);
            }
            b.swap(pivot, col);
        }
        let p = a[col * n + col];
        if p.norm_sqr() == 0.0 {
            continue;
        }
        for row in col + 1..n {
            let factor = a[row * n + col] / p;
            for c in col..n {
                let v = a[col * n + c];
                a[row * n + c] -= factor * v;
            }
            let v = b[col];
            b[row] -= factor * v;
        }
    }
    for row in (0..n).rev() {
        let mut v = b[row];
        for c in row + 1..n {
            v -= a[row * n + c] * b[c];
        }
        let p = a[row * n + row];
        b[row] = if p.norm_sqr() == 0.0 { C64::new(0.0, 0.0) } else { v / p };
    }
}

fn demix(w: &[C64], x: &[C64], d: Dims, y: &mut [C64]) {
    let (m, t) = (d.channels, d.frames);
    y.fill(C64::new(0.0, 0.0));
    for f in 0..d.freqs {
        for k in 0..m {
            for c in 0..m {
                let a = w[(f * m + k) * m + c];
                for j in 0..t {
                    y[(f * m + k) * t + j] += a * x[(f * m + c) * t + j];
                }
            }
        }
    }
}

/// `n_iter` iterations of AuxIVA with iterative projection, updating `w` (`[freq][output][channel]`)
/// in place. `normalized` rescales the outputs after every iteration.
pub fn auxiva_ip(w: &mut [C64], x: &[C64], d: Dims, n_iter: usize, model: Model, normalized: bool) {
    let (m, t, freqs) = (d.channels, d.frames, d.freqs);
    let mut sounding = vec![false; t];
    for (j, s) in sounding.iter_mut().enumerate() {
        let p: f64 = (0..freqs * m).map(|i| x[i * t + j].norm_sqr()).sum();
        *s = p > 1e-10;
    }
    let mut y = vec![C64::new(0.0, 0.0); d.len()];
    let mut r_inv = vec![0.0f64; m * t];
    let mut n = vec![t as f64; m];
    let mut v = vec![C64::new(0.0, 0.0); m * m];
    let mut wv = vec![C64::new(0.0, 0.0); m * m];
    let mut e = vec![C64::new(0.0, 0.0); m];
    for _ in 0..n_iter {
        demix(w, x, d, &mut y);
        for k in 0..m {
            let mut active = 0usize;
            for j in 0..t {
                let p: f64 = (0..freqs).map(|f| y[(f * m + k) * t + j].norm_sqr()).sum();
                let r = match model {
                    Model::Laplace => 2.0 * p.sqrt(),
                    Model::Tvg => p / freqs as f64,
                };
                let on = model == Model::Laplace || r > 1e-15;
                active += on as usize;
                r_inv[k * t + j] = if on { 1.0 / r.max(1e-15) } else { 0.0 };
            }
            n[k] = match model {
                Model::Laplace => t as f64,
                Model::Tvg => active.max(1) as f64,
            };
        }
        for f in 0..freqs {
            for s in 0..m {
                for a in 0..m {
                    for b in 0..m {
                        let mut sum = C64::new(0.0, 0.0);
                        for j in 0..t {
                            sum += x[(f * m + a) * t + j]
                                * r_inv[s * t + j]
                                * x[(f * m + b) * t + j].conj();
                        }
                        v[a * m + b] = sum / n[s];
                    }
                }
                // relative diagonal loading keeps silent or rank-deficient bins solvable
                let load = 1e-12 * (0..m).map(|a| v[a * m + a].re).sum::<f64>() + 1e-30;
                for a in 0..m {
                    v[a * m + a] += load;
                }
                let wf = &mut w[f * m * m..][..m * m];
                for a in 0..m {
                    for b in 0..m {
                        wv[a * m + b] = (0..m).map(|c| wf[a * m + c] * v[c * m + b]).sum();
                    }
                }
                for (a, e) in e.iter_mut().enumerate() {
                    *e = C64::new((a == s) as u8 as f64, 0.0);
                }
                solve(&mut wv, &mut e, m);
                let mut power = 0.0;
                for a in 0..m {
                    for b in 0..m {
                        power += (e[a].conj() * v[a * m + b] * e[b]).re;
                    }
                }
                let scale = 1.0 / power.max(1e-30).sqrt();
                for a in 0..m {
                    wf[s * m + a] = (e[a] * scale).conj();
                }
            }
        }
        if normalized {
            normalize(w, x, d, &sounding, &mut y);
        }
    }
}

fn normalize(w: &mut [C64], x: &[C64], d: Dims, sounding: &[bool], y: &mut [C64]) {
    let (m, t) = (d.channels, d.frames);
    let count = sounding.iter().filter(|&&s| s).count();
    if count == 0 {
        return;
    }
    demix(w, x, d, y);
    for k in 0..m {
        let mut g = 0.0;
        for f in 0..d.freqs {
            for j in 0..t {
                if sounding[j] {
                    g += y[(f * m + k) * t + j].norm_sqr();
                }
            }
        }
        g /= (count * d.freqs) as f64;
        if g > 1e-10 {
            let c = (1.0 / g.sqrt()) as f32 as f64; // NumPy applies a float32 factor
            for f in 0..d.freqs {
                for a in 0..m {
                    w[(f * m + k) * m + a] *= c;
                }
            }
        }
    }
}
