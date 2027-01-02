//! STFT and inverse with the conventions of ivacore/stft.py.
use std::sync::Arc;

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::{Dims, Error, C64};

/// Window length and hop, in samples (Hann window). The default (8192, 2048) suits 16 kHz.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StftConfig {
    /// Window and FFT length (even).
    pub nfft: usize,
    /// Hop between frames; divides `nfft`, at most `nfft / 2`.
    pub hop: usize,
}

impl Default for StftConfig {
    fn default() -> Self {
        StftConfig { nfft: 8192, hop: 2048 }
    }
}

impl StftConfig {
    /// Checked constructor.
    pub fn new(nfft: usize, hop: usize) -> Result<Self, Error> {
        if nfft < 4
            || !nfft.is_multiple_of(2)
            || hop < 1
            || hop > nfft / 2
            || !nfft.is_multiple_of(hop)
        {
            return Err(Error("nfft must be even, hop must divide nfft and be at most nfft/2"));
        }
        Ok(StftConfig { nfft, hop })
    }
    /// Frequency bins: `nfft / 2 + 1`.
    pub fn freqs(&self) -> usize {
        self.nfft / 2 + 1
    }
}

/// FFT plans and window for one configuration.
pub struct Stft {
    /// The configuration.
    pub config: StftConfig,
    /// The analysis window (periodic Hann).
    pub window: Vec<f64>,
    sum: f64,
    fft: Arc<dyn RealToComplex<f64>>,
    ifft: Arc<dyn ComplexToReal<f64>>,
}

impl Stft {
    /// Plans for `config`.
    pub fn new(config: StftConfig) -> Self {
        let n = config.nfft;
        let window: Vec<f64> = (0..n)
            .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos())
            .collect();
        let sum = window.iter().sum();
        let mut planner = RealFftPlanner::<f64>::new();
        let (fft, ifft) = (planner.plan_fft_forward(n), planner.plan_fft_inverse(n));
        Stft { config, window, sum, fft, ifft }
    }

    /// One frame: nfft samples to freqs bins.
    pub fn analyze(&self, segment: &mut [f64], out: &mut [C64]) {
        segment.iter_mut().zip(&self.window).for_each(|(s, w)| *s *= w);
        self.fft.process(segment, out).expect("buffer sizes are fixed");
        out.iter_mut().for_each(|v| *v /= self.sum);
    }

    /// One windowed time frame, ready to be overlap-added. `spectrum` is used as scratch.
    pub fn synthesize(&self, spectrum: &mut [C64], out: &mut [f64]) {
        let last = spectrum.len() - 1;
        spectrum[0].im = 0.0;
        spectrum[last].im = 0.0;
        self.ifft.process(spectrum, out).expect("buffer sizes are fixed");
        let gain = self.sum / self.config.nfft as f64;
        out.iter_mut().zip(&self.window).for_each(|(v, w)| *v *= w * gain);
    }

    /// `x`: `[sample][channel]` -> `[freq][channel][frame]`.
    pub fn forward(&self, x: &[f64], channels: usize) -> (Vec<C64>, Dims) {
        let (nfft, hop, freqs) = (self.config.nfft, self.config.hop, self.config.freqs());
        let samples = x.len() / channels;
        let mut total = samples + nfft; // nfft/2 of padding on both sides
        total += (hop - (total - nfft) % hop) % hop;
        let frames = (total - nfft) / hop + 1;
        let d = Dims { freqs, channels, frames };
        let mut out = vec![C64::new(0.0, 0.0); d.len()];
        let mut z = vec![0.0; total];
        let mut segment = vec![0.0; nfft];
        let mut spectrum = vec![C64::new(0.0, 0.0); freqs];
        for c in 0..channels {
            z.fill(0.0);
            for i in 0..samples {
                z[nfft / 2 + i] = x[i * channels + c];
            }
            for j in 0..frames {
                segment.copy_from_slice(&z[j * hop..][..nfft]);
                self.analyze(&mut segment, &mut spectrum);
                for f in 0..freqs {
                    out[(f * channels + c) * frames + j] = spectrum[f];
                }
            }
        }
        (out, d)
    }

    /// `[freq][channel][frame]` -> `[sample][channel]`, including the trailing padding.
    pub fn inverse(&self, x: &[C64], d: Dims) -> Vec<f64> {
        let (nfft, hop) = (self.config.nfft, self.config.hop);
        let total = nfft + (d.frames.max(1) - 1) * hop;
        let mut norm = vec![0.0; total];
        let mut sum = vec![0.0; total];
        let mut spectrum = vec![C64::new(0.0, 0.0); d.freqs];
        let mut frame = vec![0.0; nfft];
        let mut out = vec![0.0; (total - nfft) * d.channels];
        for c in 0..d.channels {
            sum.fill(0.0);
            norm.fill(0.0);
            for j in 0..d.frames {
                for f in 0..d.freqs {
                    spectrum[f] = x[(f * d.channels + c) * d.frames + j];
                }
                self.synthesize(&mut spectrum, &mut frame);
                for i in 0..nfft {
                    sum[j * hop + i] += frame[i];
                    norm[j * hop + i] += self.window[i] * self.window[i];
                }
            }
            for i in 0..total - nfft {
                let k = nfft / 2 + i;
                out[i * d.channels + c] = sum[k] / if norm[k] > 1e-10 { norm[k] } else { 1.0 };
            }
        }
        out
    }
}
