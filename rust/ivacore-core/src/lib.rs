//! Rust core of ivacore: determined blind source separation (ISS, subband splitting, band-wise
//! TVG refinement, AuxIVA-IP), STFT and the block-online processor.
//!
//! The NumPy package is the reference implementation; every function here mirrors one there.
//! Arrays are flat and row-major: an STFT `x` is `[freq][channel][frame]`, a filter bank `w` is
//! `[freq][output][channel]`.
#![forbid(unsafe_code)]

mod count;
mod ip;
mod iss;
mod noise;
mod noise_table;
mod online;
mod separate;
mod stft;
mod subspace;

pub use num_complex::Complex;

pub use count::{drop_weak_outputs, source_outputs, CountOptions, MAX_OUTPUTS};
pub use ip::auxiva_ip;
pub use iss::{band_refine, identity, make_bands, subband_split, sweep, sweep_band, Model};
pub use noise::{block_length, estimate_noise, select_outputs, NoiseEstimate};
pub use online::{Mode, OnlineConfig, OnlineSeparator, Startup};
pub use separate::{
    apply_gains, estimate, output_gains, project_back, separate, separate_counting,
    separate_dropping, EstimateOptions, Method,
};
pub use stft::{Stft, StftConfig};

pub type C32 = Complex<f32>;
pub type C64 = Complex<f64>;

/// Size of an STFT array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub freqs: usize,
    pub channels: usize,
    pub frames: usize,
}

impl Dims {
    pub fn len(&self) -> usize {
        self.freqs * self.channels * self.frames
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Invalid input; the message is shown to the caller unchanged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for Error {}
