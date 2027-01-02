//! Block-online processing. Mirrors ivacore/online.py.
use crate::separate::{apply_gains, estimate, output_gains, EstimateOptions, Method};
use crate::stft::{Stft, StftConfig};
use crate::{Dims, Error, C32, C64};

/// Which filter an output frame is computed with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The filter estimated before the frame arrived.
    Causal,
    /// Each block is held back and filtered with the filter re-estimated including it.
    Lookahead,
}

/// What is output before the first estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Startup {
    /// Nothing; the first block is output after the first estimate, filtered retroactively.
    Delayed,
    /// Microphone 0 on every output.
    Passthrough,
}

/// Settings of an [`OnlineSeparator`]; times are in STFT frames.
#[derive(Clone, Copy, Debug)]
pub struct OnlineConfig {
    /// Estimation method.
    pub method: Method,
    /// STFT of the stream.
    pub stft: StftConfig,
    /// Frames before the first estimate.
    pub start_frames: usize,
    /// Frames between estimates.
    pub update_frames: usize,
    /// Frames the estimate is made from (the most recent ones).
    pub buffer_frames: usize,
    /// See [`Mode`].
    pub mode: Mode,
    /// See [`Startup`].
    pub startup: Startup,
    /// Rescale the outputs after every iteration of the estimate.
    pub normalize: bool,
    /// Number of microphones (at least 2).
    pub channels: usize,
    /// Number of sources, between 2 and `channels`.
    pub sources: usize,
}

/// One STFT frame of all channels: `[freq][channel]`.
type Frame = Vec<C64>;

/// Block-online separation of an interleaved stream (mirrors `ivacore.OnlineSeparator`). The filter
/// is re-estimated every `update_frames` from the last `buffer_frames`; the estimate runs inside
/// [`OnlineSeparator::process`], so do not call it from a real-time audio callback.
pub struct OnlineSeparator {
    config: OnlineConfig,
    stft: Stft,
    w: Option<Vec<C32>>,
    gains: Vec<C64>,     // fitted on the buffer at the last estimate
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
    /// A separator with no input yet.
    pub fn new(config: OnlineConfig) -> Self {
        let nfft = config.stft.nfft;
        let mut s = OnlineSeparator {
            config,
            stft: Stft::new(config.stft),
            w: None,
            gains: Vec::new(),
            input: Vec::new(),
            history: Vec::new(),
            held: Vec::new(),
            ola: vec![0.0; nfft * config.sources],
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

    /// Forget all input and the filter; the next call of `process` starts a new stream.
    pub fn reset(&mut self) {
        let half = self.config.stft.nfft / 2;
        self.w = None;
        self.input = vec![0.0; half * self.config.channels];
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

    /// `chunk`: `[sample][channel]`, any length. Returns whatever output is ready.
    pub fn process(&mut self, chunk: &[f64]) -> Result<Vec<f64>, Error> {
        let m = self.config.channels;
        if !chunk.len().is_multiple_of(m) {
            return Err(Error("chunk must have shape (samples, channels)"));
        }
        if chunk.iter().any(|v| !v.is_finite()) {
            return Err(Error("chunk contains NaN or infinity"));
        }
        self.n_in += chunk.len() / m;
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
        let m = self.config.channels;
        let have = self.frames * hop + self.input.len() / m;
        let pad = total.saturating_sub(have);
        self.input.resize(self.input.len() + pad * m, 0.0);
        let mut out = Vec::new();
        self.consume(&mut out)?;
        if !self.held.is_empty() && !self.history.is_empty() {
            self.estimate()?; // short stream, or last look-ahead block
            self.release(&mut out);
        }
        self.emit(nfft - hop, &mut out); // remaining overlap
        let excess = self.n_out.saturating_sub(self.n_in);
        out.truncate(out.len().saturating_sub(excess * self.config.sources));
        self.reset();
        Ok(out)
    }

    fn consume(&mut self, out: &mut Vec<f64>) -> Result<(), Error> {
        let StftConfig { nfft, hop } = self.config.stft;
        let freqs = self.config.stft.freqs();
        let m = self.config.channels;
        let input = std::mem::take(&mut self.input);
        let mut segment = vec![0.0; nfft];
        let mut spectrum = vec![C64::new(0.0, 0.0); freqs];
        let mut pos = 0;
        while input.len() / m - pos >= nfft {
            let mut frame = vec![C64::new(0.0, 0.0); freqs * m];
            for c in 0..m {
                for i in 0..nfft {
                    segment[i] = input[(pos + i) * m + c];
                }
                self.stft.analyze(&mut segment, &mut spectrum);
                for f in 0..freqs {
                    frame[f * m + c] = spectrum[f];
                }
            }
            pos += hop;
            self.push(frame, out)?;
        }
        self.input = input[pos * m..].to_vec();
        Ok(())
    }

    fn push(&mut self, frame: Frame, out: &mut Vec<f64>) -> Result<(), Error> {
        self.frames += 1;
        self.history.push(frame.clone());
        if self.history.len() > self.config.buffer_frames {
            self.history.remove(0);
        }
        if let (Some(w), Mode::Causal) = (&self.w, self.config.mode) {
            let (x, d) = stack(std::slice::from_ref(&frame), self.config.channels);
            let y = apply_gains(w, &x, d, &self.gains);
            self.synthesize(&y, d, out);
        } else if self.w.is_none() && self.config.startup == Startup::Passthrough {
            let k = self.config.sources;
            let dry: Vec<C64> = frame
                .chunks_exact(self.config.channels)
                .flat_map(|bin| std::iter::repeat_n(bin[0], k))
                .collect();
            let d = Dims { freqs: dry.len() / k, channels: k, frames: 1 };
            self.synthesize(&dry, d, out);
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
        let (x, d) = stack(&self.history, self.config.channels);
        // a shorter first run for plain TVG-ISS, as in the evaluated online setup
        let first_tvg = self.w.is_none() && self.config.method == Method::TvgIss;
        let options = EstimateOptions {
            method: self.config.method,
            n_iter: first_tvg.then_some(60),
            normalize: self.config.normalize,
            sources: Some(self.config.sources),
        };
        let w = estimate(&x, d, self.w.as_deref(), options)?;
        self.gains = output_gains(&w, &x, d, false);
        self.w = Some(w);
        Ok(())
    }

    fn release(&mut self, out: &mut Vec<f64>) {
        if self.held.is_empty() {
            return;
        }
        let (x, d) = stack(&self.held, self.config.channels);
        self.held.clear();
        let w = self.w.as_ref().expect("estimated before release");
        let y = apply_gains(w, &x, d, &self.gains);
        self.synthesize(&y, d, out);
    }

    fn synthesize(&mut self, y: &[C64], d: Dims, out: &mut Vec<f64>) {
        let nfft = self.config.stft.nfft;
        let d = Dims { channels: self.config.sources, ..d };
        let mut spectrum = vec![C64::new(0.0, 0.0); d.freqs];
        let mut frame = vec![0.0; nfft];
        for j in 0..d.frames {
            for c in 0..d.channels {
                for f in 0..d.freqs {
                    spectrum[f] = y[(f * d.channels + c) * d.frames + j];
                }
                self.stft.synthesize(&mut spectrum, &mut frame);
                for i in 0..nfft {
                    self.ola[i * d.channels + c] += frame[i];
                }
            }
            for i in 0..nfft {
                self.norm[i] += self.stft.window[i] * self.stft.window[i];
            }
            self.emit(self.config.stft.hop, out);
        }
    }

    fn emit(&mut self, n: usize, out: &mut Vec<f64>) {
        let m = self.config.sources;
        let skip = self.skip.min(n);
        self.skip -= skip;
        for i in skip..n {
            let g = if self.norm[i] > 1e-10 { self.norm[i] } else { 1.0 };
            out.extend(self.ola[i * m..][..m].iter().map(|v| v / g));
        }
        self.n_out += n - skip;
        self.ola.copy_within(n * m.., 0);
        self.norm.copy_within(n.., 0);
        let len = self.norm.len();
        self.ola[(len - n) * m..].fill(0.0);
        self.norm[len - n..].fill(0.0);
    }
}

/// Frames `[freq][channel]` -> STFT array `[freq][channel][frame]`.
fn stack(frames: &[Frame], channels: usize) -> (Vec<C64>, Dims) {
    let freqs = frames[0].len() / channels;
    let d = Dims { freqs, channels, frames: frames.len() };
    let mut x = vec![C64::new(0.0, 0.0); d.len()];
    for (j, frame) in frames.iter().enumerate() {
        for (i, &v) in frame.iter().enumerate() {
            x[i * d.frames + j] = v;
        }
    }
    (x, d)
}
