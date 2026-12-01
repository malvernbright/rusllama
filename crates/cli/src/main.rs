mod chat;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand, ValueEnum};
use rusllama_fit::{Estimate, FitOptions, UseCase};
use rusllama_hardware::HardwareProfile;

#[derive(Parser)]
#[command(name = "rusllama", version, about = "RusLlama: run LLMs locally, sized to your machine")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum)]
enum UseCaseArg {
    General,
    Coding,
    Reasoning,
}

impl From<UseCaseArg> for UseCase {
    fn from(u: UseCaseArg) -> Self {
        match u {
            UseCaseArg::General => UseCase::General,
            UseCaseArg::Coding => UseCase::Coding,
            UseCaseArg::Reasoning => UseCase::Reasoning,
        }
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Show detected hardware
    System {
        #[arg(long)]
        json: bool,
        /// Re-run the memory bandwidth benchmark
        #[arg(long)]
        rebench: bool,
    },
    /// Recommend models that run well on this machine
    Recommend {
        #[arg(long, value_enum, default_value = "general")]
        use_case: UseCaseArg,
        /// Context length to plan for
        #[arg(long, default_value_t = 4096)]
        context: u32,
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        rebench: bool,
        /// Override available RAM in GB (e.g. if detection is off)
        #[arg(long)]
        ram: Option<f64>,
    },
    /// Download a model (default: the best recommendation for this machine)
    Pull {
        /// Catalog id, optionally with quantization: qwen3-4b or qwen3-4b:Q5_K_M
        model: Option<String>,
    },
    /// Chat with a downloaded model (id, alias, id:quant, or a .gguf path)
    Chat {
        model: String,
        /// Context window in tokens
        #[arg(long, default_value_t = 4096)]
        ctx: u32,
        #[arg(long)]
        system: Option<String>,
        #[arg(long, default_value_t = 0.7)]
        temp: f32,
        #[arg(long, default_value_t = 1024)]
        max_tokens: usize,
        /// Ask one question and exit
        #[arg(short, long)]
        prompt: Option<String>,
        /// Use the built-in echo backend (development)
        #[arg(long, hide = true)]
        mock: bool,
        /// Show llama.cpp log output
        #[arg(long)]
        verbose: bool,
    },
    /// Measure real tokens/sec for a downloaded model
    Bench {
        model: String,
        #[arg(long, default_value_t = 64)]
        tokens: usize,
        #[arg(long, default_value_t = 2048)]
        ctx: u32,
        /// Save the measured/estimated ratio and apply it to all estimates
        #[arg(long)]
        calibrate: bool,
        #[arg(long)]
        verbose: bool,
    },
    /// List downloaded models
    List,
    /// Delete a downloaded model
    Rm {
        /// id or id:quant
        model: String,
    },
    /// Fit breakdown for one model across quantizations
    Info {
        model: String,
        #[arg(long, default_value_t = 4096)]
        context: u32,
        /// Override available RAM in GB
        #[arg(long)]
        ram: Option<f64>,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::System { json, rebench } => {
            let hw = HardwareProfile::detect(rebench);
            if json {
                println!("{}", serde_json::to_string_pretty(&hw)?);
            } else {
                print_hw(&hw);
            }
        }
        Cmd::Recommend { use_case, context, limit, json, rebench, ram } => {
            let mut hw = HardwareProfile::detect(rebench);
            if let Some(r) = ram { hw.memory.available_gb = r; }
            let models = rusllama_catalog::load();
            let opts = FitOptions { context, use_case: use_case.into() };
            let mut recs = rusllama_fit::recommend(&models, &hw, &opts);
            recs.truncate(limit);
            if json {
                println!("{}", serde_json::to_string_pretty(&recs)?);
            } else {
                print_hw(&hw);
                println!();
                print_table(&recs);
                if recs.is_empty() {
                    print_no_fit(&models, &hw, &opts);
                }
                println!("\nTip: `rusllama info <model>` shows every quantization.");
            }
        }
        Cmd::Pull { model } => pull(model)?,
        Cmd::Chat { model, ctx, system, temp, max_tokens, prompt, mock, verbose } => {
            chat::cmd_chat(chat::ChatArgs { model, ctx, system, temp, max_tokens, prompt, mock, verbose })?
        }
        Cmd::Bench { model, tokens, ctx, calibrate, verbose } => chat::cmd_bench(model, ctx, tokens, calibrate, verbose)?,
        Cmd::List => list(),
        Cmd::Rm { model } => rm(&model)?,
        Cmd::Info { model, context, ram } => {
            let mut hw = HardwareProfile::detect(false);
            if let Some(r) = ram { hw.memory.available_gb = r; }
            let models = rusllama_catalog::load();
            let found = rusllama_catalog::find(&models, &model);
            let m = match found.as_slice() {
                [] => bail!("no model matches '{model}'"),
                [m] => *m,
                many => bail!(
                    "'{model}' is ambiguous: {}",
                    many.iter().map(|m| m.id.as_str()).collect::<Vec<_>>().join(", ")
                ),
            };
            let opts = FitOptions { context, ..Default::default() };
            let all = rusllama_fit::evaluate_all_quants(m, &hw, &opts);
            println!("{}  ({:.1}B params{}, ctx planned {})", m.name, m.params_b,
                m.active_params_b.map(|a| format!(", {a:.1}B active")).unwrap_or_default(),
                context.min(m.max_context));
            println!("repo: {}\n", m.repo);
            println!("{:<8} {:>9} {:>8} {:>9} {:>7} {:>8} {:>7}  {}",
                "Quant", "Weights", "KV", "Total", "RAM%", "tok/s", "Score", "Fit");
            for e in &all {
                println!("{:<8} {:>7.2}GB {:>6.2}GB {:>7.2}GB {:>6.0}% {:>8.1} {:>7.1}  {}",
                    e.quant, e.weights_gb, e.kv_cache_gb, e.total_gb,
                    e.mem_pct * 100.0, e.tok_s, e.score, e.level.label());
            }
        }
    }
    Ok(())
}

fn print_hw(hw: &HardwareProfile) {
    println!("Hardware");
    println!("  OS      {}", hw.os);
    println!("  CPU     {}", hw.cpu.brand);
    println!("          {} · {} cores / {} threads · {}", hw.cpu.arch,
        hw.cpu.physical_cores, hw.cpu.logical_cores, hw.cpu.features.join(" "));
    println!("  RAM     {:.1} GB total, {:.1} GB available", hw.memory.total_gb, hw.memory.available_gb);
    println!("  Memory bandwidth  {:.1} GB/s ({})", hw.memory.bandwidth_gbps,
        if hw.memory.bandwidth_measured { "measured" } else { "default estimate" });
    println!("  Disk    {:.1} GB free", hw.free_disk_gb);
    if (hw.speed_calibration - 1.0).abs() > 1e-9 {
        println!("  Speed calibration  {:.2}× (from `rusllama bench --calibrate`)", hw.speed_calibration);
    }
    println!("  GPU     {}", match &hw.gpu { Some(g) => format!("{} ({:.1} GB)", g.name, g.vram_gb), None => "none (CPU mode)".into() });
}

fn print_table(recs: &[Estimate]) {
    if recs.is_empty() {
        println!("No models fit the available RAM.");
        return;
    }
    println!("{:<3} {:<28} {:<7} {:>7} {:>7} {:>9}  {:<7} {:>5}",
        "#", "Model", "Quant", "RAM", "tok/s", "Speed", "Fit", "Score");
    for (i, e) in recs.iter().enumerate() {
        println!("{:<3} {:<28} {:<7} {:>5.1}GB {:>7.1} {:>9}  {:<7} {:>5.1}",
            i + 1, e.model_name, e.quant, e.total_gb, e.tok_s, e.speed_label, e.level.label(), e.score);
    }
}

fn print_no_fit(models: &[rusllama_catalog::Model], hw: &HardwareProfile, opts: &FitOptions) {
    let smallest = models
        .iter()
        .flat_map(|m| rusllama_fit::evaluate_all_quants(m, hw, opts))
        .min_by(|a, b| a.total_gb.partial_cmp(&b.total_gb).unwrap());
    if let Some(e) = smallest {
        println!(
            "\nSmallest option: {} {} needs ~{:.1} GB, but only {:.1} GB is available (of {:.1} GB total).",
            e.model_name, e.quant, e.total_gb, hw.memory.available_gb, hw.memory.total_gb
        );
        println!("Try closing apps, lowering --context, or override detection with --ram <GB>.");
    }
}

// ------------------------------------------------------------ pull / list / rm

fn human(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1e9 { format!("{:.2} GB", b / 1e9) } else { format!("{:.0} MB", b / 1e6) }
}

fn pull(arg: Option<String>) -> Result<()> {
    use std::io::Write;
    let hw = HardwareProfile::detect(false);
    let models = rusllama_catalog::load();
    let opts = FitOptions::default();

    let (model, quant_name, explicit_quant) = match arg {
        None => {
            let recs = rusllama_fit::recommend(&models, &hw, &opts);
            let Some(top) = recs.first() else {
                bail!("no model fits this machine's available RAM; try `rusllama recommend` for details")
            };
            println!("No model given. Best fit for this machine: {} ({})", top.model_name, top.quant);
            let m = models.iter().find(|m| m.id == top.model_id).unwrap();
            (m, top.quant.clone(), false)
        }
        Some(spec) => {
            let (id, q) = rusllama_catalog::split_spec(&spec);
            let found = rusllama_catalog::find(&models, &id);
            let m = match found.as_slice() {
                [] => bail!("no model matches '{id}' (see `rusllama recommend`)"),
                [m] => *m,
                many => bail!("'{id}' is ambiguous: {}", many.iter().map(|m| m.id.as_str()).collect::<Vec<_>>().join(", ")),
            };
            match q {
                Some(q) => {
                    if !m.quants.iter().any(|x| x.eq_ignore_ascii_case(&q)) {
                        bail!("{} is not available as {q}; options: {}", m.id, m.quants.join(", "));
                    }
                    (m, q.to_uppercase(), true)
                }
                None => {
                    let best = rusllama_fit::evaluate_all_quants(m, &hw, &opts)
                        .into_iter()
                        .find(|e| e.level != rusllama_fit::FitLevel::WontFit)
                        .ok_or_else(|| anyhow::anyhow!(
                            "{} does not fit in {:.1} GB of available RAM at any quantization", m.name, hw.memory.available_gb))?;
                    (m, best.quant, false)
                }
            }
        }
    };

    let spec = rusllama_catalog::quant(&quant_name).ok_or_else(|| anyhow::anyhow!("unknown quantization {quant_name}"))?;
    let est = rusllama_fit::evaluate(model, spec, &hw, &opts);
    println!("Model:   {} ({})", model.name, quant_name);
    println!("Needs:   ~{:.1} GB RAM, expect ~{:.1} tok/s on this machine", est.total_gb, est.tok_s);
    if est.level == rusllama_fit::FitLevel::WontFit {
        eprintln!("Warning: this does not fit in the {:.1} GB currently available.", hw.memory.available_gb);
    } else if explicit_quant && est.tok_s < 2.0 {
        eprintln!("Warning: this will be very slow on this machine.");
    }

    println!("Locating {} on Hugging Face…", model.repo);
    let remote = rusllama_registry::resolve(&model.repo, &model.file_for(&quant_name), &quant_name)?;
    println!("File:    {} ({})", remote.file, human(remote.size));

    let need_gb = remote.size as f64 / 1e9 * 1.05;
    if hw.free_disk_gb > 0.0 && hw.free_disk_gb < need_gb {
        bail!("not enough disk space: need ~{need_gb:.1} GB, {:.1} GB free", hw.free_disk_gb);
    }

    let store = rusllama_registry::Store::open();
    let dest = store.path_for(&remote.repo, &remote.file);
    if dest.exists() {
        println!("Already downloaded: {}", dest.display());
        return Ok(());
    }

    let mut last = std::time::Instant::now() - std::time::Duration::from_secs(1);
    let mut verifying = false;
    let mut on_progress = |p: rusllama_registry::Progress| {
        if p.done {
            eprint!("\r{:<78}\r", "");
            if remote.sha256.is_some() && !verifying {
                eprintln!("Download complete. Verifying checksum…");
                verifying = true;
            }
            return;
        }
        if last.elapsed() < std::time::Duration::from_millis(120) {
            return;
        }
        last = std::time::Instant::now();
        let frac = p.downloaded as f64 / p.total.max(1) as f64;
        let filled = (frac * 30.0) as usize;
        let remaining = (p.total - p.downloaded) as f64;
        let eta = if p.bytes_per_sec > 1.0 { (remaining / p.bytes_per_sec) as u64 } else { 0 };
        eprint!(
            "\r[{}{}] {:>3.0}%  {}/{}  {:.1} MB/s  ETA {}:{:02}  ",
            "#".repeat(filled), "-".repeat(30 - filled), frac * 100.0,
            human(p.downloaded), human(p.total), p.bytes_per_sec / 1e6, eta / 60, eta % 60
        );
        let _ = std::io::stderr().flush();
    };

    rusllama_registry::download(&remote, &dest, &mut on_progress)?;

    let sha = match &remote.sha256 {
        Some(s) => s.clone(),
        None => rusllama_registry::sha256_file(&dest)?,
    };
    store.save_meta(&rusllama_registry::Meta {
        model_id: model.id.clone(),
        model_name: model.name.clone(),
        quant: quant_name.clone(),
        repo: remote.repo.clone(),
        file: remote.file.clone(),
        size_bytes: remote.size,
        sha256: sha,
    })?;
    println!("Saved:   {}", dest.display());
    if remote.sha256.is_some() {
        println!("Checksum verified.");
    } else {
        println!("Note: the server gave no checksum, so integrity was not verified.");
    }
    println!("Next: `rusllama chat {}`", model.id);
    Ok(())
}

fn list() {
    let items = rusllama_registry::Store::open().list();
    if items.is_empty() {
        println!("No models downloaded yet. Try `rusllama pull`.");
        return;
    }
    println!("{:<28} {:<8} {:>9}  {}", "Model", "Quant", "Size", "Path");
    for m in items {
        println!("{:<28} {:<8} {:>9}  {}", m.meta.model_id, m.meta.quant, human(m.meta.size_bytes), m.path.display());
    }
}

fn rm(spec: &str) -> Result<()> {
    let (name, q) = rusllama_catalog::split_spec(spec);
    // accept aliases like gpt-oss:20b as well as catalog ids
    let models = rusllama_catalog::load();
    let id = match rusllama_catalog::find(&models, &name).as_slice() {
        [m] => m.id.clone(),
        _ => name.clone(),
    };
    let id = id.as_str();
    let q = q.as_deref();
    let store = rusllama_registry::Store::open();
    let found = store.find(id, q);
    match found.as_slice() {
        [] => bail!("no downloaded model matches '{spec}'"),
        [m] => {
            store.remove(m)?;
            println!("Removed {} ({}).", m.meta.model_id, m.meta.quant);
        }
        many => bail!(
            "'{spec}' matches several quantizations ({}); specify one, e.g. {}:{}",
            many.iter().map(|m| m.meta.quant.as_str()).collect::<Vec<_>>().join(", "), id, many[0].meta.quant
        ),
    }
    Ok(())
}
