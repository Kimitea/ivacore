//! Block-online processing. Mirrors bandiva/online.py.
use crate::separate::{estimate, project_back, EstimateOptions, Method};
use crate::stft::{Stft, StftConfig};
use crate::{Dims, Error, C32, C64};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Causal,
    Lookahead,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Startup {
    Delayed,
    Passthrough,
}

#[derive(Clone, Copy, Debug)]
pub struct OnlineConfig {
    pub method: Method,
    pub stft: StftConfig,
    pub start_frames: usize,
    pub update_frames: usize,
    pub buffer_frames: usize,
    pub mode: Mode,
    pub startup: Startup,
    pub normalize: bool,
}

/// One STFT frame of both channels: `[freq][channel]`.
type Frame = Vec<C64>;

pub struct OnlineSeparator {
    config: OnlineConfig,
    stft: Stft,
    w: Option<Vec<C32>>,
    input: Vec<f64>,     // interleaved samples not yet consumed by a frame
    history: Vec<Frame>, // estimation buffer
    held: Vec<Frame>,    // frames waiting for a filter
    ola: Vec<f64>,       // [nfft][2]
    norm: Vec<f64>,
    frames: usize,
    next_update: usize,
    skip: usize,
    n_in: usize,
    n_out: usize,
}

impl OnlineSeparator {
    pub fn new(config: OnlineConfig) -> Self {
        let nfft = config.stft.nfft;
        let mut s = OnlineSeparator {
            config,
            stft: Stft::new(config.stft),
            w: None,
            input: Vec::new(),
            history: Vec::new(),
            held: Vec::new(),
            ola: vec![0.0; nfft * 2],
            norm: vec![0.0; nfft],
            frames: 0,
            next_update: 0,
            skip: 0,
            n_in: 0,
            n_out: 0,
        };
        s.reset();
        s
    }

    pub fn reset(&mut self) {
        let half = self.config.stft.nfft / 2;
        self.w = None;
        self.input = vec![0.0; half * 2];
        self.history.clear();
        self.held.clear();
        self.ola.fill(0.0);
        self.norm.fill(0.0);
        self.frames = 0;
        self.next_update = self.config.start_frames;
        self.skip = half;
        self.n_in = 0;
        self.n_out = 0;
    }

    /// `chunk`: `[sample][2]`, any length. Returns whatever output is ready.
    pub fn process(&mut self, chunk: &[f64]) -> Result<Vec<f64>, Error> {
        if !chunk.len().is_multiple_of(2) {
            return Err(Error("chunk must have shape (samples, 2)"));
        }
        if chunk.iter().any(|v| !v.is_finite()) {
            return Err(Error("chunk contains NaN or infinity"));
        }
        self.n_in += chunk.len() / 2;
        self.input.extend_from_slice(chunk);
        let mut out = Vec::new();
        self.consume(&mut out)?;
        Ok(out)
    }

    /// Process the remaining samples, return the tail and reset.
    pub fn flush(&mut self) -> Result<Vec<f64>, Error> {
        let StftConfig { nfft, hop } = self.config.stft;
        let mut total = self.n_in + nfft;
        total += (hop - (total - nfft) % hop) % hop;
        let have = self.frames * hop + self.input.len() / 2;
        let pad = total.saturating_sub(have);
        self.input.resize(self.input.len() + pad * 2, 0.0);
        let mut out = Vec::new();
        self.consume(&mut out)?;
        if !self.held.is_empty() && !self.history.is_empty() {
            self.estimate()?; // short stream, or last look-ahead block
            self.release(&mut out);
        }
        self.emit(nfft - hop, &mut out); // remaining overlap
        let excess = self.n_out.saturating_sub(self.n_in);
        out.truncate(out.len().saturating_sub(excess * 2));
        self.reset();
        Ok(out)
    }

    fn consume(&mut self, out: &mut Vec<f64>) -> Result<(), Error> {
        let StftConfig { nfft, hop } = self.config.stft;
        let freqs = self.config.stft.freqs();
        let input = std::mem::take(&mut self.input);
        let mut segment = vec![0.0; nfft];
        let mut spectrum = vec![C64::new(0.0, 0.0); freqs];
        let mut pos = 0;
        while input.len() / 2 - pos >= nfft {
            let mut frame = vec![C64::new(0.0, 0.0); freqs * 2];
            for c in 0..2 {
                for i in 0..nfft {
                    segment[i] = input[(pos + i) * 2 + c];
                }
                self.stft.analyze(&mut segment, &mut spectrum);
                for f in 0..freqs {
                    frame[f * 2 + c] = spectrum[f];
                }
            }
            pos += hop;
            self.push(frame, out)?;
        }
        self.input = input[pos * 2..].to_vec();
        Ok(())
    }

    fn push(&mut self, frame: Frame, out: &mut Vec<f64>) -> Result<(), Error> {
        self.frames += 1;
        self.history.push(frame.clone());
        if self.history.len() > self.config.buffer_frames {
            self.history.remove(0);
        }
        if let (Some(w), Mode::Causal) = (&self.w, self.config.mode) {
            let (x, d) = stack(std::slice::from_ref(&frame));
            let y = project_back(w, &x, d);
            self.synthesize(&y, d, out);
        } else if self.w.is_none() && self.config.startup == Startup::Passthrough {
            let (mut x, d) = stack(std::slice::from_ref(&frame));
            for f in 0..d.freqs {
                x[f * 2 + 1] = x[f * 2];
            }
            self.synthesize(&x, d, out);
        } else {
            self.held.push(frame);
        }
        if self.frames == self.next_update {
            self.estimate()?;
            self.next_update += self.config.update_frames;
            self.release(out);
        }
        Ok(())
    }

    fn estimate(&mut self) -> Result<(), Error> {
        let (x, d) = stack(&self.history);
        // a shorter first run for plain TVG-ISS, as in the evaluated online setup
        let first_tvg = self.w.is_none() && self.config.method == Method::TvgIss;
        let options = EstimateOptions {
            method: self.config.method,
            n_iter: first_tvg.then_some(60),
            normalize: self.config.normalize,
        };
        self.w = Some(estimate(&x, d, self.w.as_deref(), options)?);
        Ok(())
    }

    fn release(&mut self, out: &mut Vec<f64>) {
        if self.held.is_empty() {
            return;
        }
        let (x, d) = stack(&self.held);
        self.held.clear();
        let y = project_back(self.w.as_ref().expect("estimated before release"), &x, d);
        self.synthesize(&y, d, out);
    }

    fn synthesize(&mut self, y: &[C64], d: Dims, out: &mut Vec<f64>) {
        let nfft = self.config.stft.nfft;
        let mut spectrum = vec![C64::new(0.0, 0.0); d.freqs];
        let mut frame = vec![0.0; nfft];
        for j in 0..d.frames {
            for c in 0..2 {
                for f in 0..d.freqs {
                    spectrum[f] = y[(f * 2 + c) * d.frames + j];
                }
                self.stft.synthesize(&mut spectrum, &mut frame);
                for i in 0..nfft {
                    self.ola[i * 2 + c] += frame[i];
                }
            }
            for i in 0..nfft {
                self.norm[i] += self.stft.window[i] * self.stft.window[i];
            }
            self.emit(self.config.stft.hop, out);
        }
    }

    fn emit(&mut self, n: usize, out: &mut Vec<f64>) {
        let skip = self.skip.min(n);
        self.skip -= skip;
        for i in skip..n {
            let g = if self.norm[i] > 1e-10 { self.norm[i] } else { 1.0 };
            out.push(self.ola[i * 2] / g);
            out.push(self.ola[i * 2 + 1] / g);
        }
        self.n_out += n - skip;
        self.ola.copy_within(n * 2.., 0);
        self.norm.copy_within(n.., 0);
        let len = self.norm.len();
        self.ola[(len - n) * 2..].fill(0.0);
        self.norm[len - n..].fill(0.0);
    }
}

/// Frames `[freq][channel]` -> STFT array `[freq][channel][frame]`.
fn stack(frames: &[Frame]) -> (Vec<C64>, Dims) {
    let freqs = frames[0].len() / 2;
    let d = Dims { freqs, channels: 2, frames: frames.len() };
    let mut x = vec![C64::new(0.0, 0.0); d.len()];
    for (j, frame) in frames.iter().enumerate() {
        for (i, &v) in frame.iter().enumerate() {
            x[i * d.frames + j] = v;
        }
    }
    (x, d)
}
