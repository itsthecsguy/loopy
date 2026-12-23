use std::collections::BTreeMap;

#[cfg(any(target_os = "macos", target_os = "ios"))]
use loopy_metal::{CommandTiming, ProfileReport};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StageProfile {
    pub name: String,
    pub gpu_ms: f64,
    pub wall_ms: f64,
    pub bytes: u64,
    pub calls: usize,
}

impl StageProfile {
    pub fn effective_gb_s(&self) -> f64 {
        if self.gpu_ms > 0.0 {
            (self.bytes as f64) / (self.gpu_ms * 1e-3) / 1e9
        } else {
            0.0
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EngineProfile {
    pub enabled: bool,
    pub total_gpu_ms: f64,
    pub total_wall_ms: f64,
    pub total_bytes: u64,
    pub steps: usize,
    pub tokens_processed: usize,
    pub stages: BTreeMap<String, StageProfile>,
}

impl EngineProfile {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ..Default::default()
        }
    }

    pub fn from_env() -> Self {
        let enabled = std::env::var("LOOPY_PROFILE")
            .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
            .unwrap_or(false);
        Self::new(enabled)
    }

    pub fn clear(&mut self) {
        self.total_gpu_ms = 0.0;
        self.total_wall_ms = 0.0;
        self.total_bytes = 0;
        self.steps = 0;
        self.tokens_processed = 0;
        self.stages.clear();
    }

    pub fn record_stage_bytes(&mut self, stage: &str, bytes: u64) {
        let entry = self
            .stages
            .entry(stage.to_string())
            .or_insert_with(|| StageProfile {
                name: stage.to_string(),
                ..Default::default()
            });
        entry.bytes = entry.bytes.saturating_add(bytes);
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub fn record_batch(
        &mut self,
        timing: CommandTiming,
        report: &ProfileReport,
        stage_bytes: &BTreeMap<String, u64>,
        step_bytes: u64,
        n_tok: usize,
    ) {
        self.steps += 1;
        self.tokens_processed += n_tok;
        self.total_bytes = self.total_bytes.saturating_add(step_bytes);

        if self.enabled && !report.stages.is_empty() {
            let mut batch_gpu = 0.0f64;
            let mut batch_wall = 0.0f64;
            for (name, st) in &report.stages {
                batch_gpu += st.gpu_ms;
                batch_wall += st.wall_ms;
                let entry = self
                    .stages
                    .entry(name.clone())
                    .or_insert_with(|| StageProfile {
                        name: name.clone(),
                        ..Default::default()
                    });
                entry.gpu_ms += st.gpu_ms;
                entry.wall_ms += st.wall_ms;
                entry.calls += st.calls;
            }
            for (name, &bytes) in stage_bytes {
                self.record_stage_bytes(name, bytes);
            }
            self.total_gpu_ms += batch_gpu;
            self.total_wall_ms += batch_wall;
        } else {
            self.total_gpu_ms += timing.gpu_ms;
            self.total_wall_ms += timing.wall_ms;
        }
    }

    pub fn record_async_steps(&mut self, gpu_ms: f64, wall_ms: f64, step_bytes: u64, n_tok: usize) {
        self.steps += n_tok;
        self.tokens_processed += n_tok;
        self.total_bytes = self.total_bytes.saturating_add(step_bytes);
        self.total_gpu_ms += gpu_ms;
        self.total_wall_ms += wall_ms;
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub fn record_mtp_draft(
        &mut self,
        timing: CommandTiming,
        report: &ProfileReport,
        bytes: u64,
        drafted: usize,
    ) {
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        if self.enabled {
            let (gpu_ms, wall_ms, calls) = if let Some(st) = report.stages.get("MTP Draft") {
                (st.gpu_ms, st.wall_ms, st.calls)
            } else {
                (timing.gpu_ms, timing.wall_ms, drafted.max(1))
            };
            let entry = self
                .stages
                .entry("MTP Draft".to_string())
                .or_insert_with(|| StageProfile {
                    name: "MTP Draft".to_string(),
                    ..Default::default()
                });
            entry.gpu_ms += gpu_ms;
            entry.wall_ms += wall_ms;
            entry.bytes = entry.bytes.saturating_add(bytes);
            entry.calls += calls;
            self.total_gpu_ms += gpu_ms;
            self.total_wall_ms += wall_ms;
        } else {
            self.total_gpu_ms += timing.gpu_ms;
            self.total_wall_ms += timing.wall_ms;
        }
    }

    pub fn record_step(&mut self, gpu_ms: f64, wall_ms: f64, step_bytes: u64, n_tok: usize) {
        self.steps += 1;
        self.tokens_processed += n_tok;
        self.total_bytes = self.total_bytes.saturating_add(step_bytes);
        self.total_gpu_ms += gpu_ms;
        self.total_wall_ms += wall_ms;
    }

    pub fn record_stage_timing(&mut self, name: &str, gpu_ms: f64, wall_ms: f64, bytes: u64) {
        let entry = self
            .stages
            .entry(name.to_string())
            .or_insert_with(|| StageProfile {
                name: name.to_string(),
                ..Default::default()
            });
        entry.gpu_ms += gpu_ms;
        entry.wall_ms += wall_ms;
        entry.bytes = entry.bytes.saturating_add(bytes);
        entry.calls += 1;
    }

    pub fn effective_gb_s(&self) -> f64 {
        if self.total_gpu_ms > 0.0 {
            (self.total_bytes as f64) / (self.total_gpu_ms * 1e-3) / 1e9
        } else {
            0.0
        }
    }

    pub fn ordered_stages(&self) -> Vec<StageProfile> {
        const ORDER: &[&str] = &[
            "Embed",
            "QKV",
            "Attention",
            "O-proj",
            "Shared MLP",
            "Router+Plan",
            "MoE GateUp",
            "MoE Down",
            "LM Head",
            "MTP Draft",
        ];
        let mut out = Vec::with_capacity(self.stages.len());
        for &name in ORDER {
            if let Some(st) = self.stages.get(name) {
                out.push(st.clone());
            }
        }
        for (name, st) in &self.stages {
            if !ORDER.contains(&name.as_str()) {
                out.push(st.clone());
            }
        }
        out
    }

    pub fn format_table(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "{:<14} {:>9} {:>9} {:>9} {:>9} {:>7}\n",
            "Stage", "GPU ms", "Wall ms", "MB", "GB/s", "Calls"
        ));
        for st in self.ordered_stages() {
            s.push_str(&format!(
                "{:<14} {:>9.3} {:>9.3} {:>9.2} {:>9.1} {:>7}\n",
                st.name,
                st.gpu_ms,
                st.wall_ms,
                (st.bytes as f64) / 1e6,
                st.effective_gb_s(),
                st.calls
            ));
        }
        s.push_str(&format!(
            "{:<14} {:>9.3} {:>9.3} {:>9.2} {:>9.1} {:>7}\n",
            "TOTAL",
            self.total_gpu_ms,
            self.total_wall_ms,
            (self.total_bytes as f64) / 1e6,
            self.effective_gb_s(),
            self.steps
        ));
        s
    }
}
