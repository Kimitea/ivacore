//! Principal-subspace reduction for more microphones than sources. Mirrors `subspace` in
//! ivacore/separate.py.
use crate::ip::solve;
use crate::{Dims, C64};

/// Eigenvectors (columns of the returned n x n matrix) and eigenvalues of a Hermitian matrix,
/// by cyclic Jacobi rotations.
pub(crate) fn eigen(a: &mut [C64], n: usize) -> (Vec<C64>, Vec<f64>) {
    let mut v = vec![C64::new(0.0, 0.0); n * n];
    (0..n).for_each(|i| v[i * n + i] = C64::new(1.0, 0.0));
    let total: f64 = a.iter().map(|x| x.norm_sqr()).sum();
    for _ in 0..30 {
        let off: f64 = (0..n * n).filter(|i| i / n != i % n).map(|i| a[i].norm_sqr()).sum();
        if off <= 1e-30 * total {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                let r = apq.norm();
                if r == 0.0 {
                    continue;
                }
                let theta = 0.5 * (2.0 * r).atan2(a[p * n + p].re - a[q * n + q].re);
                let (s, c) = theta.sin_cos();
                let phase = apq / r;
                // rotate the columns p, q of a and v, then the rows of a
                for m in [&mut *a, &mut v] {
                    for i in 0..n {
                        let (x, y) = (m[i * n + p], m[i * n + q]);
                        m[i * n + p] = x * c + y * phase.conj() * s;
                        m[i * n + q] = y * c - x * phase * s;
                    }
                }
                for j in 0..n {
                    let (x, y) = (a[p * n + j], a[q * n + j]);
                    a[p * n + j] = x * c + y * phase * s;
                    a[q * n + j] = y * c - x * phase.conj() * s;
                }
            }
        }
    }
    let values = (0..n).map(|i| a[i * n + i].re).collect();
    (v, values)
}

/// `x` `[freq][m][frame]` reduced to its `k`-dimensional principal subspace per bin, in the
/// coordinates of the first `k` microphones. Returns `(z, a, b)` with `z = a x`,
/// `a` `[freq][k][m]` and `b` `[freq][m][k]` mapping back.
pub(crate) fn subspace(x: &[C64], d: Dims, k: usize) -> (Vec<C64>, Vec<C64>, Vec<C64>) {
    let (m, t) = (d.channels, d.frames);
    let zero = C64::new(0.0, 0.0);
    let lam = 1e-12 * x.iter().map(|v| v.norm_sqr()).sum::<f64>() / d.freqs as f64 + 1e-30;
    let mut z = vec![zero; d.freqs * k * t];
    let mut a = vec![zero; d.freqs * k * m];
    let mut b = vec![zero; d.freqs * m * k];
    let mut cov = vec![zero; m * m];
    let mut proj = vec![zero; m * m];
    for f in 0..d.freqs {
        let xf = &x[f * m * t..][..m * t];
        for i in 0..m {
            for j in 0..m {
                let (u, w) = (&xf[i * t..][..t], &xf[j * t..][..t]);
                cov[i * m + j] = u.iter().zip(w).map(|(u, w)| u * w.conj()).sum();
            }
            if i < k {
                cov[i * m + i] += lam;
            }
        }
        let (v, values) = eigen(&mut cov, m);
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&i, &j| values[j].total_cmp(&values[i]));
        for i in 0..m {
            for j in 0..m {
                proj[i * m + j] =
                    order[..k].iter().map(|&e| v[i * m + e] * v[j * m + e].conj()).sum();
            }
        }
        a[f * k * m..][..k * m].copy_from_slice(&proj[..k * m]);
        // b head = proj[:, :k], solved row by row as head^T b_row^T = proj_row^T
        for i in 0..m {
            let mut head: Vec<C64> = (0..k * k).map(|h| proj[(h % k) * m + h / k]).collect();
            (0..k).for_each(|h| head[h * k + h] += 1e-10);
            let mut row = proj[i * m..][..k].to_vec();
            solve(&mut head, &mut row, k);
            b[f * m * k + i * k..][..k].copy_from_slice(&row);
        }
        let zf = &mut z[f * k * t..][..k * t];
        for i in 0..k {
            for c in 0..m {
                let g = proj[i * m + c];
                for (z, x) in zf[i * t..][..t].iter_mut().zip(&xf[c * t..][..t]) {
                    *z += g * x;
                }
            }
        }
    }
    (z, a, b)
}
