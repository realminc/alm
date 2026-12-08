//! ALM's single network on `oa::ml::nn` blocks: a shared `Empyrealm`
//! Mamba-3/attention trunk plus modality input stems and named task heads —
//! `alm::ml::nn::Alm`.

pub mod alm;

pub use alm::{Alm, AlmConfig, DenoiseFrontend, InputStem};

/// Signal-rate denoise contract: 16 kHz mono input, 128-point centered STFT, 32-sample hop.
pub const RATE: u32 = 16_000;
pub const FFT: u32 = 128;
pub const HOP: u32 = 32;
pub const BINS: usize = (FFT / 2 + 1) as usize;
