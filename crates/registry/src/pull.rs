//! High-level "pull a model" flow shared by the CLI and the web server.

use crate::{download, resolve, sha256_file, Meta, Progress, RemoteFile, Store};
use anyhow::{anyhow, bail, Result};
use rusllama_catalog::Model;
use rusllama_fit::{Estimate, FitLevel, FitOptions};
use rusllama_hardware::HardwareProfile;
use std::path::PathBuf;

/// What will be downloaded, decided from a spec like `qwen3:4b`, `qwen3-4b:Q5_K_M`, or nothing
/// (= best recommendation for this machine).
pub struct Plan {
    pub model: Model,
    pub quant: String,
    pub est: Estimate,
    /// True if the user named the quantization themselves.
    pub explicit_quant: bool,
    /// True if no spec was given and the recommender chose.
    pub auto_picked: bool,
}

pub fn plan(spec: Option<&str>, hw: &HardwareProfile) -> Result<Plan> {
    let models = rusllama_catalog::load();
    let opts = FitOptions::default();

    let (model, quant_name, explicit_quant, auto_picked) = match spec {
        None => {
            let recs = rusllama_fit::recommend(&models, hw, &opts);
            let top = recs
                .first()
                .ok_or_else(|| anyhow!("no model fits this machine's available RAM"))?;
            let m = models
                .iter()
                .find(|m| m.id == top.model_id)
                .unwrap()
                .clone();
            (m, top.quant.clone(), false, true)
        }
        Some(spec) => {
            let (id, q) = rusllama_catalog::split_spec(spec);
            let found = rusllama_catalog::find(&models, &id);
            let m = match found.as_slice() {
                [] => bail!("no model matches '{id}'"),
                [m] => (*m).clone(),
                many => bail!(
                    "'{id}' is ambiguous: {}",
                    many.iter()
                        .map(|m| m.id.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            };
            match q {
                Some(q) => {
                    if !m.quants.iter().any(|x| x.eq_ignore_ascii_case(&q)) {
                        bail!(
                            "{} is not available as {q}; options: {}",
                            m.id,
                            m.quants.join(", ")
                        );
                    }
                    (m, q, true, false)
                }
                None => {
                    let best = rusllama_fit::evaluate_all_quants(&m, hw, &opts)
                        .into_iter()
                        .find(|e| e.level != FitLevel::WontFit)
                        .ok_or_else(|| {
                            anyhow!(
                                "{} does not fit in {:.1} GB of available RAM at any quantization",
                                m.name,
                                hw.memory.available_gb
                            )
                        })?;
                    (m, best.quant, false, false)
                }
            }
        }
    };

    let qs = rusllama_catalog::quant(&quant_name)
        .ok_or_else(|| anyhow!("unknown quantization {quant_name}"))?;
    let est = rusllama_fit::evaluate(&model, qs, hw, &opts);
    Ok(Plan {
        model,
        quant: quant_name,
        est,
        explicit_quant,
        auto_picked,
    })
}

/// Ask Hugging Face for the exact file, size and checksum.
pub fn locate(plan: &Plan) -> Result<RemoteFile> {
    resolve(
        &plan.model.repo,
        &plan.model.file_for(&plan.quant),
        &plan.quant,
    )
}

pub struct Pulled {
    pub path: PathBuf,
    pub already_present: bool,
    pub verified: bool,
}

/// Download (resuming if needed), verify and register the model in the local store.
pub fn fetch(
    plan: &Plan,
    remote: &RemoteFile,
    hw: &HardwareProfile,
    progress: &mut dyn FnMut(Progress),
) -> Result<Pulled> {
    let need_gb = remote.size as f64 / 1e9 * 1.05;
    if hw.free_disk_gb > 0.0 && hw.free_disk_gb < need_gb {
        bail!(
            "not enough disk space: need ~{need_gb:.1} GB, {:.1} GB free",
            hw.free_disk_gb
        );
    }
    let store = Store::open();
    let dest = store.path_for(&remote.repo, &remote.file);
    if dest.exists() {
        return Ok(Pulled {
            path: dest,
            already_present: true,
            verified: false,
        });
    }
    download(remote, &dest, progress)?;
    let sha = match &remote.sha256 {
        Some(s) => s.clone(),
        None => sha256_file(&dest)?,
    };
    store.save_meta(&Meta {
        model_id: plan.model.id.clone(),
        model_name: plan.model.name.clone(),
        quant: plan.quant.clone(),
        repo: remote.repo.clone(),
        file: remote.file.clone(),
        size_bytes: remote.size,
        sha256: sha,
    })?;
    Ok(Pulled {
        path: dest,
        already_present: false,
        verified: remote.sha256.is_some(),
    })
}
