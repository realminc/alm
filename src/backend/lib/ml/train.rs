//! Training machinery: config composition, metrics, and checkpoint ownership
//! for `alm-train`. Progress rendering and step timing belong to the OA
//! `Training` session (`ProgressBarCallback`), not this crate.

pub mod config;
pub mod metrics;

pub use config::{
	DatasetConfig, RunConfig, TrainPhase, TrainingConfig, load_model_config, load_run_config,
};
pub use metrics::MetricsWriter;
