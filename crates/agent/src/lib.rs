pub mod code;
pub mod mcp;

use anyhow::{Context, Result};
use std::path::PathBuf;

/// Path of an agent data file: `$RUSLLAMA_HOME/agent/<name>`, else `~/.rusllama/agent/<name>`.
/// Files written by older builds to `~/agent/` are copied across on first use.
pub fn data_file(name: &str) -> Result<PathBuf> {
    if let Some(home) = std::env::var_os("RUSLLAMA_HOME") {
        return Ok(PathBuf::from(home).join("agent").join(name));
    }
    let home = dirs::home_dir().context("could not determine home directory")?;
    let path = home.join(".rusllama").join("agent").join(name);
    let legacy = home.join("agent").join(name);
    if !path.exists() && legacy.is_file() {
        std::fs::create_dir_all(path.parent().context("no parent directory")?)?;
        std::fs::copy(&legacy, &path)?;
    }
    Ok(path)
}
