use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::Duration;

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
    let home = std::env::var_os("RUSLLAMA_HOME")
        .map(PathBuf::from)
        .or_else(|| dirs::home_dir().map(|path| path.join(".rusllama")))
        .context("could not determine home directory")?;
    Ok(home.join("agent").join("mcp.json"))
}

fn load() -> Result<Vec<Server>> {
    let path = config_path()?;
    match fs::read(&path) {
        Ok(bytes) => {
            Ok(serde_json::from_slice(&bytes).context("MCP server config is invalid JSON")?)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(e.into()),
    }
}

fn save(servers: &[Server]) -> Result<()> {
    let path = config_path()?;
    fs::create_dir_all(path.parent().unwrap())?;
    fs::write(path, serde_json::to_vec_pretty(servers)?)?;
    Ok(())
}

pub fn list() -> Result<Vec<Server>> {
    load()
}

pub fn add(server: Server) -> Result<()> {
    anyhow::ensure!(
        !server.name.trim().is_empty(),
        "MCP server name cannot be empty"
    );
    anyhow::ensure!(
        !server.command.trim().is_empty(),
        "MCP command cannot be empty"
    );
    let mut servers = load()?;
    anyhow::ensure!(
        !servers.iter().any(|s| s.name == server.name),
        "an MCP server with that name already exists"
    );
    servers.push(server);
    save(&servers)
}

pub fn remove(name: &str) -> Result<bool> {
    let mut servers = load()?;
    let len = servers.len();
    servers.retain(|s| s.name != name);
    if len != servers.len() {
        save(&servers)?;
    }
    Ok(len != servers.len())
}

pub fn tools(name: &str) -> Result<Value> {
    request(name, "tools/list", json!({}))
}

pub fn call(name: &str, tool: &str, arguments: Value) -> Result<Value> {
    request(
        name,
        "tools/call",
        json!({"name": tool, "arguments": arguments}),
    )
}

fn request(name: &str, method: &str, params: Value) -> Result<Value> {
    let server = load()?
        .into_iter()
        .find(|s| s.name == name)
        .ok_or_else(|| anyhow!("unknown MCP server '{name}'"))?;
    let mut child = Command::new(&server.command)
        .args(&server.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .with_context(|| format!("could not start MCP server '{}'", server.name))?;
    let mut input = child.stdin.take().context("MCP server stdin unavailable")?;
    let stdout = child
        .stdout
        .take()
        .context("MCP server stdout unavailable")?;
    let (sender, receiver) = mpsc::sync_channel(16);
    thread::spawn(move || {
        let mut output = BufReader::new(stdout);
        loop {
            let mut line = String::new();
            match output.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    if line.to_ascii_lowercase().starts_with("content-length:") {
                        let Some(length) = line
                            .split_once(':')
                            .and_then(|(_, n)| n.trim().parse::<usize>().ok())
                        else {
                            break;
                        };
                        if length > 2 * 1024 * 1024 {
                            break;
                        }
                        loop {
                            let mut header = String::new();
                            if output.read_line(&mut header).is_err() {
                                break;
                            }
                            if header.trim().is_empty() {
                                break;
                            }
                        }
                        let mut body = vec![0; length];
                        if output.read_exact(&mut body).is_err() {
                            break;
                        }
                        if let Ok(value) = serde_json::from_slice::<Value>(&body) {
                            if sender.send(value).is_err() {
                                break;
                            }
                        }
                    } else if line.trim().is_empty() {
                        continue;
                    } else if let Ok(value) = serde_json::from_str::<Value>(&line) {
                        if sender.send(value).is_err() {
                            break;
                        }
                    }
                }
            }
        }
    });
    let result = (|| -> Result<Value> {
        write_message(
            &mut input,
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{
                "protocolVersion":"2024-11-05",
                "capabilities":{},
                "clientInfo":{"name":"rusllama-agent","version":env!("CARGO_PKG_VERSION")}
            }}),
        )?;
        let init = read_response(&receiver, 1)?;
        if let Some(error) = init.get("error") {
            bail!("MCP initialization failed: {error}");
        }
        write_message(
            &mut input,
            json!({"jsonrpc":"2.0","method":"notifications/initialized","params":{}}),
        )?;
        write_message(
            &mut input,
            json!({"jsonrpc":"2.0","id":2,"method":method,"params":params}),
        )?;
        let response = read_response(&receiver, 2)?;
        if let Some(error) = response.get("error") {
            bail!("MCP {method} failed: {error}");
        }
        Ok(response.get("result").cloned().unwrap_or(Value::Null))
    })();
    drop(input);
    let _ = child.kill();
    let _ = child.wait();
    result
}

fn write_message(writer: &mut impl Write, value: Value) -> Result<()> {
    let body = serde_json::to_vec(&value)?;
    write!(writer, "Content-Length: {}\r\n\r\n", body.len())?;
    writer.write_all(&body)?;
    writer.flush()?;
    Ok(())
}

fn read_response(receiver: &Receiver<Value>, id: u64) -> Result<Value> {
    loop {
        let value = receiver
            .recv_timeout(Duration::from_secs(30))
            .map_err(|error| {
                anyhow!("timed out or disconnected waiting for MCP response: {error}")
            })?;
        if value.get("id").and_then(Value::as_u64) == Some(id) {
            return Ok(value);
        }
    }
}
