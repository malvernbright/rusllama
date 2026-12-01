//! `chat` and `bench` commands.

use anyhow::{bail, Result};
use rusllama_engine::{Backend, ChatMessage, GenParams, LoadOptions, MockBackend};
use rusllama_fit::FitOptions;
use rusllama_hardware::HardwareProfile;
use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub struct ModelRef {
    pub path: PathBuf,
    pub model_id: Option<String>,
    pub quant: Option<String>,
}

/// Accepts a path to a .gguf file, or a downloaded model: id, alias, or id:quant.
pub fn resolve_model(spec: &str) -> Result<ModelRef> {
    let p = Path::new(spec);
    if spec.ends_with(".gguf") && p.exists() {
        return Ok(ModelRef { path: p.to_path_buf(), model_id: None, quant: None });
    }
    let (name, q) = rusllama_catalog::split_spec(spec);
    let models = rusllama_catalog::load();
    let id = match rusllama_catalog::find(&models, &name).as_slice() {
        [m] => m.id.clone(),
        _ => name.clone(),
    };
    let store = rusllama_registry::Store::open();
    match store.find(&id, q.as_deref()).first() {
        Some(m) => Ok(ModelRef {
            path: m.path.clone(),
            model_id: Some(m.meta.model_id.clone()),
            quant: Some(m.meta.quant.clone()),
        }),
        None => bail!("'{spec}' is not downloaded. Run `rusllama pull {spec}` first (see `rusllama list`)."),
    }
}

fn load_backend(r: &ModelRef, ctx: u32, mock: bool, verbose: bool) -> Result<(Box<dyn Backend>, HardwareProfile)> {
    let hw = HardwareProfile::detect(false);
    if mock {
        return Ok((Box::new(MockBackend::new(ctx)), hw));
    }
    let opts = LoadOptions { n_ctx: ctx, n_threads: hw.cpu.physical_cores as i32, verbose };
    eprintln!("Loading {} ({} threads)…", r.path.display(), opts.n_threads);
    let t = Instant::now();
    let b = rusllama_engine::load(&r.path, &opts)?;
    eprintln!("Loaded in {:.1}s · context {} tokens", t.elapsed().as_secs_f64(), b.context_len());
    Ok((b, hw))
}

fn stats_line(s: &rusllama_engine::GenStats) -> String {
    format!(
        "[{} prompt tok ({} cached) · {} generated · {:.1} tok/s{}]",
        s.prompt_tokens,
        s.reused_tokens,
        s.gen_tokens,
        s.gen_tps(),
        if s.truncated { " · stopped at limit" } else { "" }
    )
}

/// One conversational turn: stream the reply, keep history consistent.
fn turn(
    backend: &mut dyn Backend,
    history: &mut Vec<ChatMessage>,
    user: &str,
    params: &GenParams,
) -> Result<rusllama_engine::GenStats> {
    history.push(ChatMessage::user(user));
    let mut reply = String::new();
    let result = backend.chat(history, params, &mut |piece| {
        reply.push_str(piece);
        print!("{piece}");
        let _ = std::io::stdout().flush();
        true
    });
    println!();
    match result {
        Ok(stats) => {
            history.push(ChatMessage::assistant(reply.trim()));
            Ok(stats)
        }
        Err(e) => {
            history.pop(); // drop the user message that failed
            Err(e)
        }
    }
}

pub struct ChatArgs {
    pub model: String,
    pub ctx: u32,
    pub system: Option<String>,
    pub temp: f32,
    pub max_tokens: usize,
    pub prompt: Option<String>,
    pub mock: bool,
    pub verbose: bool,
}

pub fn cmd_chat(a: ChatArgs) -> Result<()> {
    let r = if a.mock { ModelRef { path: PathBuf::new(), model_id: None, quant: None } } else { resolve_model(&a.model)? };
    let (mut backend, _hw) = load_backend(&r, a.ctx, a.mock, a.verbose)?;
    let params = GenParams { max_tokens: a.max_tokens, temperature: a.temp, ..Default::default() };

    let base: Vec<ChatMessage> = a.system.iter().map(|s| ChatMessage::system(s)).collect();
    let mut history = base.clone();

    // One-shot mode
    if let Some(p) = a.prompt {
        let stats = turn(backend.as_mut(), &mut history, &p, &params)?;
        eprintln!("{}", stats_line(&stats));
        return Ok(());
    }

    let interactive = std::io::stdin().is_terminal();
    if interactive {
        eprintln!("Chatting with {}. Commands: /reset  /help  /exit\n", backend.name());
    }
    let stdin = std::io::stdin();
    loop {
        if interactive {
            eprint!("> ");
            let _ = std::io::stderr().flush();
        }
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match line {
            "/exit" | "/quit" | "/bye" => break,
            "/reset" => {
                history = base.clone();
                backend.reset();
                eprintln!("(conversation cleared)");
                continue;
            }
            "/help" => {
                eprintln!("/reset  clear the conversation\n/exit   quit");
                continue;
            }
            _ => {}
        }
        match turn(backend.as_mut(), &mut history, line, &params) {
            Ok(stats) => eprintln!("{}\n", stats_line(&stats)),
            Err(e) => eprintln!("error: {e}\n"),
        }
    }
    Ok(())
}

const BENCH_PROMPT: &str = "You are helping plan a long coastal hike. The route follows cliffs, \
fishing villages and pebble beaches over five days, with an overnight stay in a different harbour \
town each evening. Weather can change quickly, there are few shops between villages, and some \
sections of the path are only passable at low tide. Write a detailed day-by-day plan covering \
what to pack, how much water and food to carry, how to read the tide tables, and what to do if the \
weather turns. Be specific and practical.";

pub fn cmd_bench(model: String, ctx: u32, tokens: usize, calibrate: bool, verbose: bool) -> Result<()> {
    let r = resolve_model(&model)?;
    let (mut backend, hw) = load_backend(&r, ctx, false, verbose)?;
    let params = GenParams { max_tokens: tokens, temperature: 0.0, ..Default::default() };
    let msgs = vec![ChatMessage::user(BENCH_PROMPT)];

    eprintln!("Warm-up…");
    let _ = backend.chat(&msgs, &GenParams { max_tokens: 4, ..params.clone() }, &mut |_| true)?;
    backend.reset();

    eprintln!("Benchmarking ({tokens} tokens, greedy)…");
    let s = backend.chat(&msgs, &params, &mut |_| true)?;
    println!("Prompt processing : {:>7.1} tok/s  ({} tokens in {:.2}s)", s.prompt_tps(), s.prompt_tokens, s.prompt_secs);
    println!("Generation        : {:>7.1} tok/s  ({} tokens in {:.2}s)", s.gen_tps(), s.gen_tokens, s.gen_secs);
    if s.gen_tokens < 8 {
        eprintln!("Note: the model stopped after {} tokens, so the generation number is noisy.", s.gen_tokens);
    }

    // Compare with the estimate for this model, if it is in the catalog.
    let models = rusllama_catalog::load();
    let est = r.model_id.as_ref().and_then(|id| {
        let m = models.iter().find(|m| &m.id == id)?;
        let q = rusllama_catalog::quant(r.quant.as_deref()?)?;
        Some(rusllama_fit::evaluate(m, q, &hw, &FitOptions::default()))
    });
    if let Some(e) = est {
        let raw = e.tok_s / hw.speed_calibration;
        let ratio = s.gen_tps() / raw;
        println!("\nEstimated         : {:>7.1} tok/s  (before calibration: {:.1})", e.tok_s, raw);
        println!("Measured / raw    : {ratio:>7.2}×");
        if !(0.05..=20.0).contains(&ratio) {
            println!("A ratio of {ratio:.2}× is implausible (wrong model, tiny model, or the machine was busy); not saving it.");
        } else if calibrate && s.gen_tokens >= 8 {
            let p = rusllama_hardware::save_calibration(ratio)?;
            println!("Saved calibration {ratio:.2}× → {} (applies to all estimates)", p.display());
        } else if s.gen_tokens >= 8 {
            println!("Run again with --calibrate to apply this correction to all estimates.");
        }
    } else {
        println!("\n(Model is not in the catalog, so no estimate to compare against.)");
    }
    Ok(())
}
