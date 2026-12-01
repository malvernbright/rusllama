//! Bundled model catalog + quantization table.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy)]
pub struct QuantSpec {
    pub name: &'static str,
    /// Approximate average bits per weight in GGUF.
    pub bits_per_weight: f64,
    /// Relative quality retained vs fp16 (rough heuristic, 0..1).
    pub quality: f64,
}

pub const QUANTS: &[QuantSpec] = &[
    QuantSpec { name: "Q3_K_M", bits_per_weight: 3.9, quality: 0.86 },
    QuantSpec { name: "Q4_K_M", bits_per_weight: 4.85, quality: 0.93 },
    QuantSpec { name: "Q5_K_M", bits_per_weight: 5.7, quality: 0.96 },
    QuantSpec { name: "Q6_K", bits_per_weight: 6.56, quality: 0.98 },
    QuantSpec { name: "Q8_0", bits_per_weight: 8.5, quality: 0.995 },
];

pub fn quant(name: &str) -> Option<&'static QuantSpec> {
    QUANTS.iter().find(|q| q.name.eq_ignore_ascii_case(name))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Model {
    pub id: String,
    pub name: String,
    pub family: String,
    /// Total parameters in billions.
    pub params_b: f64,
    /// Active parameters per token (MoE). `None` for dense models.
    pub active_params_b: Option<f64>,
    pub layers: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub max_context: u32,
    pub tags: Vec<String>,
    /// Hugging Face repo that hosts GGUF files.
    pub repo: String,
    /// Filename template; `{QUANT}` = Q4_K_M, `{quant}` = q4_k_m.
    pub file_pattern: String,
    pub quants: Vec<String>,
    /// Ollama-style names, e.g. "gpt-oss:20b".
    #[serde(default)]
    pub aliases: Vec<String>,
    /// Known real file sizes (GB) per quantization; overrides the bits-per-weight estimate.
    #[serde(default)]
    pub file_sizes_gb: Option<HashMap<String, f64>>,
}

impl Model {
    pub fn is_moe(&self) -> bool {
        self.active_params_b.is_some()
    }

    pub fn file_for(&self, quant: &str) -> String {
        self.file_pattern
            .replace("{QUANT}", &quant.to_uppercase())
            .replace("{quant}", &quant.to_lowercase())
    }

    /// Weight size in GB for a quantization: the known file size if we have it, else an estimate.
    pub fn weights_gb(&self, q: &QuantSpec) -> f64 {
        self.file_sizes_gb
            .as_ref()
            .and_then(|m| m.get(q.name).copied())
            .unwrap_or(self.params_b * q.bits_per_weight / 8.0)
    }

    pub fn has_tag(&self, tag: &str) -> bool {
        self.tags.iter().any(|t| t == tag)
    }
}

const BUNDLED: &str = include_str!("../data/models.json");

pub fn load() -> Vec<Model> {
    serde_json::from_str(BUNDLED).expect("bundled models.json is invalid")
}

/// Find by exact id or alias, else substring match on id / name / alias.
pub fn find<'a>(models: &'a [Model], query: &str) -> Vec<&'a Model> {
    let q = query.trim().to_lowercase();
    if let Some(m) = models
        .iter()
        .find(|m| m.id == q || m.aliases.iter().any(|a| a.to_lowercase() == q))
    {
        return vec![m];
    }
    models
        .iter()
        .filter(|m| {
            m.id.contains(&q)
                || m.name.to_lowercase().contains(&q)
                || m.aliases.iter().any(|a| a.to_lowercase().contains(&q))
        })
        .collect()
}

/// Split "model[:quant]". The suffix counts as a quantization only if it is one
/// (so "gpt-oss:20b" stays a model name and "qwen3-4b:Q5_K_M" splits).
pub fn split_spec(spec: &str) -> (String, Option<String>) {
    if let Some((head, tail)) = spec.rsplit_once(':') {
        if quant(tail).is_some() {
            return (head.to_string(), Some(tail.to_uppercase()));
        }
    }
    (spec.to_string(), None)
}
