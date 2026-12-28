use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const MAX_FILE_BYTES: u64 = 512 * 1024;
const MAX_INDEX_BYTES: u64 = 64 * 1024 * 1024;
const MAX_INDEX_FILES: usize = 2000;
const CHUNK_CHARS: usize = 1800;
const OVERLAP_CHARS: usize = 250;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk {
    pub path: String,
    pub text: String,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct Index {
    root: String,
    chunks: Vec<Chunk>,
}

fn index_path() -> Result<PathBuf> {
    let home = std::env::var_os("RUSLLAMA_HOME")
        .map(PathBuf::from)
        .or_else(dirs::home_dir)
        .ok_or_else(|| anyhow!("could not determine home directory"))?;
    Ok(home.join("agent").join("index.json"))
}

fn supported(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|v| v.to_str())
            .unwrap_or("")
            .to_ascii_lowercase()
            .as_str(),
        "txt"
            | "md"
            | "markdown"
            | "rst"
            | "csv"
            | "tsv"
            | "json"
            | "yaml"
            | "yml"
            | "toml"
            | "xml"
            | "html"
            | "htm"
            | "log"
            | "rs"
            | "py"
            | "js"
            | "jsx"
            | "ts"
            | "tsx"
            | "css"
            | "scss"
            | "sql"
            | "sh"
            | "bash"
            | "c"
            | "h"
            | "cpp"
            | "hpp"
            | "go"
            | "java"
            | "kt"
            | "swift"
            | "rb"
            | "php"
            | "pdf"
            | "docx"
            | "odt"
            | "pptx"
    )
}

fn extract_text(path: &Path) -> Result<String> {
    let ext = path
        .extension()
        .and_then(|v| v.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if matches!(ext.as_str(), "pdf" | "docx" | "odt" | "pptx") {
        let (program, args): (&str, Vec<&str>) = if ext == "pdf" {
            ("pdftotext", vec!["-layout", "-", "-"])
        } else {
            ("pandoc", vec!["-t", "plain"])
        };
        let output = if ext == "pdf" {
            Command::new(program)
                .arg(args[0])
                .arg(path)
                .arg("-")
                .output()
        } else {
            Command::new(program)
                .arg(path)
                .args(args)
                .arg("-o")
                .arg("-")
                .output()
        }
        .with_context(|| format!("{} is required to extract text from .{ext} files", program))?;
        if !output.status.success() {
            bail!(
                "{} could not extract {}: {}",
                program,
                path.display(),
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }
        return String::from_utf8(output.stdout)
            .context("document extractor returned non-UTF-8 text");
    }
    fs::read_to_string(path).with_context(|| format!("{} is not UTF-8 text", path.display()))
}

fn chunks_for(path: &str, text: &str) -> Vec<Chunk> {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < chars.len() {
        let mut end = (start + CHUNK_CHARS).min(chars.len());
        if end < chars.len() {
            if let Some(boundary) = chars[start..end].iter().rposition(|c| c.is_whitespace()) {
                if boundary > CHUNK_CHARS / 2 {
                    end = start + boundary;
                }
            }
        }
        let text: String = chars[start..end].iter().collect();
        if !text.trim().is_empty() {
            chunks.push(Chunk {
                path: path.into(),
                text,
            });
        }
        if end == chars.len() {
            break;
        }
        start = end.saturating_sub(OVERLAP_CHARS).max(start + 1);
    }
    chunks
}

fn visit(
    root: &Path,
    dir: &Path,
    out: &mut Vec<Chunk>,
    files: &mut usize,
    bytes: &mut u64,
) -> Result<()> {
    for item in fs::read_dir(dir).with_context(|| format!("could not read {}", dir.display()))? {
        let item = item?;
        let path = item.path();
        let name = item.file_name();
        if item.file_type()?.is_symlink() {
            continue;
        }
        if name.to_string_lossy().starts_with('.') {
            continue;
        }
        if path.is_dir() {
            if matches!(
                name.to_str(),
                Some("target" | "node_modules" | "vendor" | "dist" | "build")
            ) {
                continue;
            }
            visit(root, &path, out, files, bytes)?;
            continue;
        }
        if *files >= MAX_INDEX_FILES || *bytes >= MAX_INDEX_BYTES {
            return Ok(());
        }
        if !path.is_file() || !supported(&path) {
            continue;
        }
        let size = fs::metadata(&path)?.len();
        if size > MAX_FILE_BYTES || size > MAX_INDEX_BYTES.saturating_sub(*bytes) {
            continue;
        }
        let rel = path.strip_prefix(root)?.to_string_lossy().into_owned();
        match extract_text(&path) {
            Ok(text) => out.extend(chunks_for(&rel, &text)),
            Err(error) => eprintln!("Skipping {rel}: {error}"),
        }
        *bytes += size;
        *files += 1;
    }
    Ok(())
}

pub fn index(path: &Path) -> Result<(usize, usize)> {
    let root = path.canonicalize()?;
    if !root.is_dir() {
        bail!("index path must be a directory");
    }
    let mut chunks = Vec::new();
    let mut files = 0;
    let mut bytes = 0;
    visit(&root, &root, &mut chunks, &mut files, &mut bytes)?;
    let target = index_path()?;
    fs::create_dir_all(target.parent().unwrap())?;
    fs::write(
        &target,
        serde_json::to_vec(&Index {
            root: root.display().to_string(),
            chunks: chunks.clone(),
        })?,
    )?;
    Ok((files, chunks.len()))
}

pub fn search(query: &str, limit: usize) -> Result<Vec<Chunk>> {
    let path = index_path()?;
    let data = fs::read(&path).with_context(|| {
        format!(
            "no document index at {}; run `agent index PATH` first",
            path.display()
        )
    })?;
    let index: Index = serde_json::from_slice(&data).context("document index is corrupt")?;
    let query_terms: HashSet<String> = token_set(query);
    if query_terms.is_empty() {
        return Ok(Vec::new());
    }
    let mut ranked: Vec<(usize, f64)> = index
        .chunks
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let words = token_set(&c.text);
            let overlap = query_terms.intersection(&words).count() as f64;
            let coverage = overlap / query_terms.len() as f64;
            let density = overlap / (words.len() as f64).sqrt().max(1.0);
            (i, coverage + density)
        })
        .filter(|(_, score)| *score > 0.0)
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    Ok(ranked
        .into_iter()
        .take(limit.clamp(1, 12))
        .map(|(i, _)| index.chunks[i].clone())
        .collect())
}

pub fn context(query: &str, limit: usize) -> Result<String> {
    let matches = search(query, limit)?;
    Ok(matches
        .into_iter()
        .map(|c| format!("--- {} ---\n{}", c.path, c.text))
        .collect::<Vec<_>>()
        .join("\n\n"))
}

fn token_set(text: &str) -> HashSet<String> {
    let mut counts = HashMap::<String, usize>::new();
    for word in text
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| w.chars().count() > 2)
    {
        *counts.entry(word.to_lowercase()).or_default() += 1;
    }
    counts.into_keys().collect()
}

#[cfg(test)]
fn validate_relative(path: &Path) -> bool {
    !path.as_os_str().is_empty()
        && !path.is_absolute()
        && path
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_overlap_and_keep_source_path() {
        let text = "word ".repeat(900);
        let chunks = chunks_for("src/a.rs", &text);
        assert!(chunks.len() > 1);
        assert!(chunks.iter().all(|c| c.path == "src/a.rs"));
        assert!(chunks[0].text.ends_with(&chunks[1].text[..100]));
    }

    #[test]
    fn rejects_absolute_and_parent_paths() {
        assert!(!validate_relative(Path::new("../secret")));
        assert!(!validate_relative(Path::new("/etc/passwd")));
        assert!(validate_relative(Path::new("src/main.rs")));
    }
}
