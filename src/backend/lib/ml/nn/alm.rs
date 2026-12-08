//! `Alm` — ALM's shared `Empyrealm` Mamba-3/attention trunk with modality
//! input stems and named task heads, persisted as `.oam` checkpoints.
//!
//! Trunk backbone entries live under `trunk_backbone.*` across every task so
//! cross-stage transfer (`load_weights_partial_on`) shares the same trunk tree
//! while each modality owns its own input stem (`trunk_embed` for framewise
//! linear features, `stem_lookahead` for ±2-frame temporal-context STFT frames,
//! `stem_conv1`/`stem_conv2` for 4× strided log-Mel audio subsampling) and
//! task head (`head_<task>`).

use std::rc::Rc;

use oa::matrix::PadMode;
use oa::ml::nn::{Conv1d, Empyrealm, EmpyrealmConfig, Linear};
use oa::ml::{Module, ModuleRegistry};
use oa::{DType, Error, Matrix, Result, Runtime};

use super::BINS;

/// Signal-rate speech enhancement frontend selected by `alm.model.v1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DenoiseFrontend {
	/// 16 kHz, 512-pt / 160-hop (100 Hz) STFT + 1-tap Complex Ratio Mask (v1).
	#[default]
	Crm16k,
	/// 48 kHz, 1024-pt (960-sample 20 ms window) / 480-hop (100 Hz) STFT +
	/// two-stage full-band 32-ERB real gain & low-band (0–5.25 kHz) 5-tap
	/// multi-frame Complex Deep Filtering with per-frame `alpha` gating (v2).
	ErbDf5_48k,
}

impl DenoiseFrontend {
	/// Parse the `alm.model.v1` `"denoise.frontend"` token.
	pub fn parse(token: &str) -> Result<Self> {
		match token {
			"crm_16k" | "crm_16k_512_160" => Ok(Self::Crm16k),
			"erb_df5_48k" | "erb_df5_48k_1024_480" => Ok(Self::ErbDf5_48k),
			other => Err(Error::invalid_argument(format!(
				"unknown denoise frontend {other:?}; expected 'crm_16k' or 'erb_df5_48k'"
			))),
		}
	}

	/// Canonical config token for this frontend.
	pub const fn as_str(self) -> &'static str {
		match self {
			Self::Crm16k => "crm_16k",
			Self::ErbDf5_48k => "erb_df5_48k",
		}
	}

	/// Model audio sample rate in Hz.
	pub const fn sample_rate(self) -> u32 {
		match self {
			Self::Crm16k => 16_000,
			Self::ErbDf5_48k => 48_000,
		}
	}

	/// STFT FFT size (power of two).
	pub const fn fft_size(self) -> u32 {
		match self {
			Self::Crm16k => 512,
			Self::ErbDf5_48k => 1_024,
		}
	}

	/// STFT Hann analysis/synthesis window size in samples.
	pub const fn win_size(self) -> u32 {
		match self {
			Self::Crm16k => 512,
			// 20 ms exact 50% overlap at 480-sample hop (matching DeepFilterNet).
			Self::ErbDf5_48k => 960,
		}
	}

	/// STFT hop size in samples (exact 10 ms / 100 Hz for both frontends).
	pub const fn hop_size(self) -> u32 {
		match self {
			Self::Crm16k => 160,
			Self::ErbDf5_48k => 480,
		}
	}

	/// Positive-frequency STFT bin count (`fft_size / 2 + 1`).
	pub const fn bins(self) -> usize {
		(self.fft_size() / 2 + 1) as usize
	}

	/// Input feature channels entering `stem_lookahead`.
	pub const fn input_channels(self) -> usize {
		match self {
			Self::Crm16k => 257 * 3,
			// 32 ERB log-energy bands + 112 low-band complex bins (re, im).
			Self::ErbDf5_48k => 32 + 112 * 2,
		}
	}

	/// Output channels predicted by `head_denoise`.
	pub const fn head_channels(self) -> usize {
		match self {
			Self::Crm16k => 257 * 2,
			// 32 ERB gains + 112 * 5 * 2 complex DF taps + 1 DeepFilterNet3 alpha gate.
			Self::ErbDf5_48k => 32 + 112 * 5 * 2 + 1,
		}
	}

	/// Default 256-frame (`2.55 s`) training and chunking window in samples.
	pub const fn default_frame(self) -> usize {
		255 * self.hop_size() as usize
	}

	/// Interior raised-cosine overlap-add crossfade width in samples (`127` hops).
	pub const fn overlap_samples(self) -> usize {
		127 * self.hop_size() as usize
	}
}

/// Input adapter projecting modality features into the shared trunk width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputStem {
	/// Frame-synchronous `Linear(bins -> width)` projection (v0 pilots).
	Linear { bins: usize },
	/// Frame-synchronous `Conv1d(bins -> width, k=kernel, s=1, p=kernel/2) + GELU`
	/// stem giving symmetric local lookahead (e.g. `k = 5` → ±20 ms at 100 Hz)
	/// before the causal trunk.
	ConvLookahead { bins: usize, kernel: usize },
	/// 2× strided `Conv1d(k=3, s=2, p=1) + GELU` acoustic subsampler (4× time
	/// downsampling: e.g. 100 Hz 80-band log-Mel → 25 Hz semantic trunk frames).
	ConvMel { mels: usize },
}

impl InputStem {
	/// Expected trailing feature dimension of the `[B, T, F]` input tensor.
	pub const fn feature_width(self) -> usize {
		match self {
			Self::Linear { bins } | Self::ConvLookahead { bins, .. } => bins,
			Self::ConvMel { mels } => mels,
		}
	}

	/// Output sequence length produced by this stem for `frames` input frames.
	pub const fn output_frames(self, frames: usize) -> usize {
		match self {
			Self::Linear { .. } | Self::ConvLookahead { .. } => frames,
			Self::ConvMel { .. } => frames.div_ceil(2).div_ceil(2),
		}
	}
}

/// Resolved trunk, stem, and head sizing for an [`Alm`] network.
#[derive(Clone, Debug)]
pub struct AlmConfig {
	/// Trunk width (`Empyrealm` model width).
	pub width: usize,
	/// Packed sequence length the attention blocks run at (trunk frames).
	pub seq: usize,
	/// Mixer block count.
	pub layers: usize,
	/// Attention block period; `0` disables attention entirely.
	pub attention_every: usize,
	/// Routed expert count; `0` selects the dense SwiGLU feed-forward.
	pub moe_experts: usize,
	/// Experts activated per token when `moe_experts` is nonzero.
	pub moe_experts_per_token: usize,
	/// Initializer seed base for stem/backbone/heads.
	pub seed: u64,
	/// Modality input stem feeding the shared trunk.
	pub stem: InputStem,
	/// `(name, out_width)` task heads; the first entry is the default head.
	pub heads: Vec<(String, usize)>,
	/// Signal-rate denoise frontend contract (`Crm16k` default, `ErbDf5_48k` v2).
	pub denoise_frontend: DenoiseFrontend,
}

impl Default for AlmConfig {
	fn default() -> Self {
		Self {
			width: 128,
			seq: 256,
			layers: 6,
			attention_every: 3,
			moe_experts: 0,
			moe_experts_per_token: 0,
			seed: 0xAA11,
			stem: InputStem::Linear { bins: BINS },
			heads: vec![("denoise".to_string(), BINS)],
			denoise_frontend: DenoiseFrontend::Crm16k,
		}
	}
}

enum Stem {
	Linear {
		bins: usize,
		embed: Rc<Linear>,
	},
	ConvLookahead {
		bins: usize,
		conv: Rc<Conv1d>,
	},
	ConvMel {
		mels: usize,
		conv1: Rc<Conv1d>,
		conv2: Rc<Conv1d>,
	},
}

/// Shared Empyrealm trunk plus modality stem and named `Linear` task heads.
///
/// Attention blocks require packed `[B, S = seq, D]` sequences, so forward
/// pads the post-stem frame axis to a multiple of `seq`, folds chunk index
/// into the batch, and slices the head output back to the post-stem length.
pub struct Alm {
	stem: Stem,
	backbone: Rc<Empyrealm>,
	heads: Vec<(String, Rc<Linear>)>,
	default_head: String,
	seq: usize,
	width: usize,
	registry: ModuleRegistry,
}

impl Alm {
	/// Construct stem, trunk, and heads on `runtime`; registration order is the
	/// `.oam` load contract.
	pub fn new_on(runtime: &Runtime, config: &AlmConfig) -> Result<Self> {
		if config.heads.is_empty() {
			return Err(Error::invalid_argument(
				"AlmConfig requires at least one head",
			));
		}
		let mut registry = ModuleRegistry::new();
		let stem = match config.stem {
			InputStem::Linear { bins } => {
				if bins == 0 {
					return Err(Error::invalid_argument(
						"AlmConfig linear stem requires nonzero bins",
					));
				}
				let embed = Rc::new(Linear::new_with_seed_on(
					runtime,
					bins,
					config.width,
					config.seed,
				)?);
				registry.register_module("trunk_embed", embed.clone() as Rc<dyn Module>)?;
				Stem::Linear { bins, embed }
			}
			InputStem::ConvLookahead { bins, kernel } => {
				if bins == 0 || kernel == 0 || kernel % 2 == 0 {
					return Err(Error::invalid_argument(
						"AlmConfig conv-lookahead stem requires nonzero bins and odd kernel size",
					));
				}
				let conv = Rc::new(Conv1d::new_with_seed_on(
					runtime,
					bins,
					config.width,
					kernel,
					1,
					kernel / 2,
					1,
					config.seed ^ 0xD001,
				)?);
				registry.register_module("stem_lookahead", conv.clone() as Rc<dyn Module>)?;
				Stem::ConvLookahead { bins, conv }
			}
			InputStem::ConvMel { mels } => {
				if mels == 0 {
					return Err(Error::invalid_argument(
						"AlmConfig conv-mel stem requires nonzero mels",
					));
				}
				let conv1 = Rc::new(Conv1d::new_with_seed_on(
					runtime,
					mels,
					config.width,
					3,
					2,
					1,
					1,
					config.seed ^ 0xC001,
				)?);
				let conv2 = Rc::new(Conv1d::new_with_seed_on(
					runtime,
					config.width,
					config.width,
					3,
					2,
					1,
					1,
					config.seed ^ 0xC002,
				)?);
				registry.register_module("stem_conv1", conv1.clone() as Rc<dyn Module>)?;
				registry.register_module("stem_conv2", conv2.clone() as Rc<dyn Module>)?;
				Stem::ConvMel { mels, conv1, conv2 }
			}
		};
		// The token embedding is unreachable through `forward_embedded`. The
		// backbone's named entries attach directly instead of the module so
		// `embed.weight` stays out of the tree: captured AdamW requires one
		// stable gradient per parameter and full-tree checkpointing requires
		// the optimizer to cover every registered name.
		let backbone = Rc::new(Empyrealm::new_with_seed_on(
			runtime,
			2,
			EmpyrealmConfig {
				layers: config.layers,
				attention_every: config.attention_every,
				moe_experts: config.moe_experts,
				moe_experts_per_token: config.moe_experts_per_token,
				..EmpyrealmConfig::new(config.width, config.seq)
			},
			config.seed ^ 0x5EED,
		)?);
		for named in backbone.all_named_parameters()? {
			if !named.path().starts_with("embed.") {
				registry.attach_parameter(
					format!("trunk_backbone.{}", named.path()),
					named.parameter(),
				)?;
			}
		}
		for named in backbone.all_named_buffers()? {
			registry.attach_buffer(format!("trunk_backbone.{}", named.path()), named)?;
		}
		for state in backbone.all_named_rng_states()? {
			registry.attach_rng_state(format!("trunk_backbone.{}", state.path()), state)?;
		}
		let mut heads = Vec::with_capacity(config.heads.len());
		for (index, (name, out_width)) in config.heads.iter().enumerate() {
			if name.is_empty() || out_width == &0 {
				return Err(Error::invalid_argument(format!(
					"AlmConfig head {index} requires a name and nonzero width"
				)));
			}
			let head = Rc::new(Linear::new_with_seed_on(
				runtime,
				config.width,
				*out_width,
				config.seed ^ 0xBEEF ^ (index as u64),
			)?);
			registry.register_module(format!("head_{name}"), head.clone() as Rc<dyn Module>)?;
			heads.push((name.clone(), head));
		}
		Ok(Self {
			stem,
			backbone,
			heads,
			default_head: config.heads[0].0.clone(),
			seq: config.seq,
			width: config.width,
			registry,
		})
	}

	/// Names of the registered task heads, in registration order.
	pub fn heads(&self) -> Vec<&str> {
		self.heads.iter().map(|(name, _)| name.as_str()).collect()
	}

	/// Forward `input`'s `[B, T, F]` feature frames through the configured stem,
	/// shared trunk, and named head.
	pub fn forward_head(&self, head: &str, input: &Matrix) -> Result<Matrix> {
		let expected_features = match &self.stem {
			Stem::Linear { bins, .. } | Stem::ConvLookahead { bins, .. } => *bins,
			Stem::ConvMel { mels, .. } => *mels,
		};
		let &[batch, sequence, features] = input.shape() else {
			return Err(Error::invalid_argument(format!(
				"Alm expects [B, S, {expected_features}] input; found {:?}",
				input.shape()
			)));
		};
		if input.dtype() != DType::F32 || features != expected_features || batch == 0 || sequence == 0 {
			return Err(Error::invalid_argument(format!(
				"Alm requires nonempty F32 [B, S, {expected_features}]; found {:?} {}",
				input.shape(),
				input.dtype().token()
			)));
		}
		let head = self
			.heads
			.iter()
			.find(|(name, _)| name == head)
			.map(|(_, head)| head)
			.ok_or_else(|| {
				Error::invalid_argument(format!(
					"Alm has no head {head:?}; registered: {:?}",
					self.heads()
				))
			})?;
		let (embedded, out_sequence) = match &self.stem {
			Stem::Linear { embed, .. } => {
				let chunks = sequence.div_ceil(self.seq);
				let padded = chunks * self.seq;
				let features = if padded == sequence {
					input.clone()
				} else {
					input.pad(&[0, 0, 0, padded - sequence, 0, 0], PadMode::Constant, 0.0)?
				};
				(embed.forward(&features)?, sequence)
			}
			Stem::ConvLookahead { conv, .. } => {
				// [B, T, F] -> [B, F, T] -> Conv1d(k, s=1, p=k/2) + GELU -> [B, T, D]
				let channels_first = input.transpose(1, 2)?;
				let h = oa::ml::matrix::gelu(&conv.forward(&channels_first)?)?;
				let sub = h.transpose(1, 2)?;
				let chunks = sequence.div_ceil(self.seq);
				let padded = chunks * self.seq;
				let padded_sub = if padded == sequence {
					sub
				} else {
					sub.pad(&[0, 0, 0, padded - sequence, 0, 0], PadMode::Constant, 0.0)?
				};
				(padded_sub, sequence)
			}
			Stem::ConvMel { conv1, conv2, .. } => {
				// [B, T, M] -> [B, M, T] -> 2x stride-2 Conv1d+GELU -> [B, T/4, D]
				let channels_first = input.transpose(1, 2)?;
				let h1 = oa::ml::matrix::gelu(&conv1.forward(&channels_first)?)?;
				let h2 = oa::ml::matrix::gelu(&conv2.forward(&h1)?)?;
				let sub = h2.transpose(1, 2)?;
				let sub_sequence = sub.shape()[1];
				let chunks = sub_sequence.div_ceil(self.seq);
				let padded = chunks * self.seq;
				let padded_sub = if padded == sub_sequence {
					sub
				} else {
					sub.pad(
						&[0, 0, 0, padded - sub_sequence, 0, 0],
						PadMode::Constant,
						0.0,
					)?
				};
				(padded_sub, sub_sequence)
			}
		};
		let padded = embedded.shape()[1];
		let chunks = padded / self.seq;
		let packed = embedded.reshape([batch * chunks, self.seq, self.width])?;
		let mixed = self.backbone.forward_embedded(&packed)?;
		let restored = mixed.reshape([batch, padded, self.width])?;
		head.forward(&restored)?.slice(1, 0, out_sequence as i64)
	}
}

impl Module for Alm {
	fn forward(&self, input: &Matrix) -> Result<Matrix> {
		self.forward_head(&self.default_head, input)
	}

	fn registry(&self) -> &ModuleRegistry {
		&self.registry
	}
}
