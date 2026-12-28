use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Server {
    pub name: String,
    #[serde(default = "default_service")]
    pub service: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
}

fn default_service() -> String {
    "MCP".into()
}

fn config_path() -> Result<PathBuf> {
    Ok(rusllama_registry::home().join("agent").join("mcp.json"))
}

pub fn list() -> Result<Vec<Server>> {
    let path = config_path()?;
    match fs::read(&path) {
        Ok(bytes) => {
            Ok(serde_json::from_slice(&bytes).context("MCP connection config is invalid JSON")?)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(error) => Err(error.into()),
    }
}

pub fn add(server: Server) -> Result<()> {
    anyhow::ensure!(
        !server.name.trim().is_empty(),
        "connection name cannot be empty"
    );
    anyhow::ensure!(
        !server.command.trim().is_empty(),
        "MCP command cannot be empty"
    );
    anyhow::ensure!(
        !server.service.trim().is_empty(),
        "integration type cannot be empty"
    );
    anyhow::ensure!(server.name.len() <= 80, "connection name is too long");
    anyhow::ensure!(
        server.args.len() <= 64 && server.args.iter().all(|arg| arg.len() <= 4096),
        "MCP arguments exceed the configuration limit"
    );
    let mut servers = list()?;
    anyhow::ensure!(
        !servers.iter().any(|existing| existing.name == server.name),
        "connection name already exists"
    );
    servers.push(server);
    save(&servers)
}

pub fn remove(name: &str) -> Result<bool> {
    let mut servers = list()?;
    let before = servers.len();
    servers.retain(|server| server.name != name);
    if servers.len() != before {
        save(&servers)?;
        Ok(true)
    } else {
        Ok(false)
    }
}

fn save(servers: &[Server]) -> Result<()> {
    let path = config_path()?;
    let parent = path
        .parent()
        .context("MCP config has no parent directory")?;
    fs::create_dir_all(parent)?;
    let temporary = path.with_extension("json.tmp");
    fs::write(&temporary, serde_json::to_vec_pretty(servers)?)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&temporary, fs::Permissions::from_mode(0o600))?;
    }
    fs::rename(temporary, path)?;
    Ok(())
}
