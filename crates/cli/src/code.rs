//! `code` command: the read-only coding agent, running on the local engine.

use anyhow::Result;
use rusllama_engine::{ChatMessage, GenParams, LoadOptions};
use rusllama_hardware::HardwareProfile;
use std::io::{BufRead, IsTerminal, Write};
use std::path::Path;

pub fn cmd_code(
    model: &str,
    dir: &Path,
    ctx: u32,
    max_tokens: usize,
    prompt: Option<String>,
    verbose: bool,
) -> Result<()> {
    let workspace = agent::code::Workspace::new(dir)?;
    let model = rusllama_registry::resolve_local(model)?;
    let hw = HardwareProfile::detect(false);
    let opts = LoadOptions { n_ctx: ctx, n_threads: hw.cpu.physical_cores as i32, verbose };
    eprintln!("Loading {}…", model.path.display());
    let mut backend = rusllama_engine::load(&model.path, &opts)?;
    let ctx = backend.context_len() as usize;
    let max_tokens = max_tokens.min(ctx / 4);
    let params = GenParams { max_tokens, temperature: 0.2, ..Default::default() };
    let mut session = agent::code::Session::new(workspace, ctx.saturating_sub(max_tokens));

    let mut ask = |session: &mut agent::code::Session, question: &str| {
        session.ask(
            question,
            &mut |messages| {
                let messages: Vec<ChatMessage> =
                    messages.iter().map(|m| ChatMessage::new(m.role, &m.content)).collect();
                let mut reply = String::new();
                backend.chat(&messages, &params, &mut |piece| {
                    reply.push_str(piece);
                    true
                })?;
                Ok(reply)
            },
            &mut |step| eprintln!("  · {step}"),
        )
    };

    if let Some(question) = prompt {
        println!("{}", ask(&mut session, &question)?);
        return Ok(());
    }
    let interactive = std::io::stdin().is_terminal();
    if interactive {
        eprintln!("Reading {} (read-only). Commands: /reset  /exit", session.root().display());
    }
    loop {
        if interactive {
            eprint!("code> ");
            std::io::stderr().flush()?;
        }
        let mut line = String::new();
        if std::io::stdin().lock().read_line(&mut line)? == 0 {
            break;
        }
        match line.trim() {
            "" => {}
            "/exit" | "/quit" => break,
            "/reset" => session.reset(),
            question => match ask(&mut session, question) {
                Ok(answer) => println!("{answer}\n"),
                Err(e) => eprintln!("error: {e:#}\n"),
            },
        }
    }
    Ok(())
}
