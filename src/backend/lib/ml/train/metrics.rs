//! JSONL metrics sink — one object per event under `var/metrics/`.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Appends one JSON object per line; the file is created (with parents) on
/// open and events are flushed per call so a killed run loses nothing.
pub struct MetricsWriter {
	file: File,
	path: PathBuf,
	run: String,
}

impl MetricsWriter {
	/// Open `path` for appending; `run` is stamped onto every event.
	pub fn open(path: &Path, run: &str) -> oa::Result<Self> {
		if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
			std::fs::create_dir_all(parent).map_err(|e| {
				oa::Error::invalid_argument(format!(
					"cannot create metrics dir {}: {e}",
					parent.display()
				))
			})?;
		}
		let file = OpenOptions::new()
			.create(true)
			.append(true)
			.open(path)
			.map_err(|e| {
				oa::Error::invalid_argument(format!("cannot open metrics {}: {e}", path.display()))
			})?;
		Ok(Self {
			file,
			path: path.to_path_buf(),
			run: run.to_string(),
		})
	}

	pub fn path(&self) -> &Path {
		&self.path
	}

	/// Write one event; `fields` are merged into `{"run": ..., ...fields}`.
	pub fn emit(&mut self, event: &str, fields: &serde_json::Map<String, serde_json::Value>) {
		let mut line = serde_json::Map::with_capacity(fields.len() + 2);
		line.insert(
			"run".to_string(),
			serde_json::Value::from(self.run.as_str()),
		);
		line.insert("event".to_string(), serde_json::Value::from(event));
		for (key, value) in fields {
			line.insert(key.clone(), value.clone());
		}
		if let Ok(text) = serde_json::to_string(&serde_json::Value::Object(line)) {
			let _ = self.file.write_all(text.as_bytes());
			let _ = self.file.write_all(b"\n");
			let _ = self.file.flush();
		}
	}

	/// Convenience emitter for scalar fields.
	pub fn emit_scalars(&mut self, event: &str, fields: &[(&str, f64)]) {
		let map: serde_json::Map<String, serde_json::Value> = fields
			.iter()
			.map(|(k, v)| (k.to_string(), serde_json::Value::from(*v)))
			.collect();
		self.emit(event, &map);
	}
}
