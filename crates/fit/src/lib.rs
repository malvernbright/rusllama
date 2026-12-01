//! Fit, speed and scoring estimates (CPU-first).

use rusllama_catalog::{Model, QuantSpec, QUANTS};
use rusllama_hardware::HardwareProfile;
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum FitLevel {
    Perfect,
    Good,
    Tight,
    WontFit,
}

impl FitLevel {
    pub fn label(self) -> &'static str {
        match self {
            FitLevel::Perfect => "Perfect",
            FitLevel::Good => "Good",
            FitLevel::Tight => "Tight",
            FitLevel::WontFit => "No fit",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UseCase {
    General,
    Coding,
    Reasoning,
}

impl UseCase {
    fn tag(self) -> Option<&'static str> {
        match self {
            UseCase::General => None,
            UseCase::Coding => Some("coding"),
            UseCase::Reasoning => Some("reasoning"),
        }
    }
    /// (fit, speed, quality, context)
    fn weights(self) -> (f64, f64, f64, f64) {
        match self {
            UseCase::General => (0.25, 0.30, 0.35, 0.10),
            UseCase::Coding => (0.20, 0.20, 0.50, 0.10),
            UseCase::Reasoning => (0.20, 0.15, 0.55, 0.10),
        }
    }
}

#[derive(Debug, Clone)]
pub struct FitOptions {
    pub context: u32,
    pub use_case: UseCase,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self { context: 4096, use_case: UseCase::General }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Estimate {
    pub model_id: String,
    pub model_name: String,
    pub quant: String,
    pub repo: String,
    pub file: String,
    pub context: u32,
    pub weights_gb: f64,
    pub kv_cache_gb: f64,
    pub overhead_gb: f64,
    pub total_gb: f64,
    /// Share of *available* RAM this would use (0..).
    pub mem_pct: f64,
    pub level: FitLevel,
    pub tok_s: f64,
    pub speed_label: &'static str,
    pub fit_score: f64,
    pub speed_score: f64,
    pub quality_score: f64,
    pub context_score: f64,
    pub score: f64,
    pub is_moe: bool,
}

/// Evaluate one model + quantization on the given hardware.
pub fn evaluate(model: &Model, q: &QuantSpec, hw: &HardwareProfile, opts: &FitOptions) -> Estimate {
    let ctx = opts.context.min(model.max_context);

    // --- memory ---
    let weights_gb = model.weights_gb(q);
    // fp16 K and V caches
    let kv_bytes = 2.0 * model.layers as f64 * model.kv_heads as f64 * model.head_dim as f64
        * ctx as f64 * 2.0;
    let kv_cache_gb = kv_bytes / 1024f64.powi(3);
    let overhead_gb = 0.6 + 0.03 * weights_gb;
    let total_gb = weights_gb + kv_cache_gb + overhead_gb;

    let avail = hw.memory.available_gb.max(0.1);
    let mem_pct = total_gb / avail;
    let level = if mem_pct <= 0.60 {
        FitLevel::Perfect
    } else if mem_pct <= 0.80 {
        FitLevel::Good
    } else if mem_pct <= 0.95 {
        FitLevel::Tight
    } else {
        FitLevel::WontFit
    };

    // --- speed (memory-bandwidth bound; MoE only streams active experts) ---
    // bytes streamed per token: active params × effective bytes/param of this file
    let active_gb = model.active_params_b.unwrap_or(model.params_b) * (weights_gb / model.params_b);
    let efficiency = if hw.cpu.has("avx512f") {
        0.65
    } else if hw.cpu.has("avx2") || hw.cpu.has("dotprod") {
        0.55
    } else if hw.cpu.has("neon") || hw.cpu.has("avx") {
        0.45
    } else {
        0.35
    };
    let tok_s = hw.memory.bandwidth_gbps / active_gb * efficiency * hw.speed_calibration;
    let speed_label = if tok_s >= 10.0 {
        "fast"
    } else if tok_s >= 5.0 {
        "usable"
    } else if tok_s >= 2.0 {
        "slow"
    } else {
        "too slow"
    };

    // --- scores (0..1) ---
    let fit_score = match level {
        FitLevel::Perfect => 1.0,
        FitLevel::Good => 0.8,
        FitLevel::Tight => 0.5,
        FitLevel::WontFit => 0.0,
    };
    let mut speed_score = (tok_s / 15.0).clamp(0.0, 1.0);
    if tok_s < 2.0 {
        speed_score *= 0.3;
    }
    // MoE: blend active and total params (geometric mean) as a quality proxy.
    let eff_params = match model.active_params_b {
        Some(a) => (a * model.params_b).sqrt(),
        None => model.params_b,
    };
    let size_quality = ((eff_params + 0.5).ln() - 0.5f64.ln()) / (70.5f64.ln() - 0.5f64.ln());
    let quality_score = (size_quality * q.quality).clamp(0.0, 1.0);
    let context_score = ((model.max_context as f64 / 2048.0).log2() / 6.0).clamp(0.0, 1.0);

    let (wf, ws, wq, wc) = opts.use_case.weights();
    let mut score = wf * fit_score + ws * speed_score + wq * quality_score + wc * context_score;
    // Speed gates: a model that crawls is not a good recommendation however well it fits.
    if tok_s < 2.0 {
        score *= 0.35;
    } else if tok_s < 5.0 {
        score *= 0.85;
    }
    if level == FitLevel::WontFit {
        score = 0.0;
    }

    Estimate {
        model_id: model.id.clone(),
        model_name: model.name.clone(),
        quant: q.name.to_string(),
        repo: model.repo.clone(),
        file: model.file_for(q.name),
        context: ctx,
        weights_gb,
        kv_cache_gb,
        overhead_gb,
        total_gb,
        mem_pct,
        level,
        tok_s,
        speed_label,
        fit_score,
        speed_score,
        quality_score,
        context_score,
        score: score * 100.0,
        is_moe: model.is_moe(),
    }
}

/// All quantizations of a model, best score first.
pub fn evaluate_all_quants(model: &Model, hw: &HardwareProfile, opts: &FitOptions) -> Vec<Estimate> {
    let mut v: Vec<Estimate> = QUANTS
        .iter()
        .filter(|q| model.quants.iter().any(|n| n.eq_ignore_ascii_case(q.name)))
        .map(|q| evaluate(model, q, hw, opts))
        .collect();
    v.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    v
}

/// Best quantization per model that fits, ranked by score.
pub fn recommend(models: &[Model], hw: &HardwareProfile, opts: &FitOptions) -> Vec<Estimate> {
    let tag = opts.use_case.tag();
    let mut out: Vec<Estimate> = models
        .iter()
        .filter(|m| tag.map_or(true, |t| m.has_tag(t)))
        .filter_map(|m| {
            evaluate_all_quants(m, hw, opts)
                .into_iter()
                .find(|e| e.level != FitLevel::WontFit && e.tok_s >= 2.0)
        })
        .collect();
    out.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    out
}
