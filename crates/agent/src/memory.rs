use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Note {
    pub id: u64,
    pub created_at: u64,
    pub text: String,
}

fn path() -> Result<PathBuf> {
    let home = std::env::var_os("RUSLLAMA_HOME")
        .map(PathBuf::from)
        .or_else(dirs::home_dir)
        .context("could not determine home directory")?;
    Ok(home.join("agent").join("memory.json"))
}

fn load() -> Result<Vec<Note>> {
    let path = path()?;
    match fs::read(&path) {
        Ok(bytes) => Ok(serde_json::from_slice(&bytes).context("memory file is invalid JSON")?),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(e.into()),
    }
}

fn save(notes: &[Note]) -> Result<()> {
    let path = path()?;
    fs::create_dir_all(path.parent().unwrap())?;
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, serde_json::to_vec_pretty(notes)?)?;
    fs::rename(tmp, path)?;
    Ok(())
}

pub fn add(text: &str) -> Result<Note> {
    let text = text.trim();
    anyhow::ensure!(!text.is_empty(), "memory note cannot be empty");
    anyhow::ensure!(text.len() <= 16_384, "memory note exceeds 16 KiB");
    let mut notes = load()?;
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let note = Note {
        id: notes.iter().map(|n| n.id).max().unwrap_or(0) + 1,
        created_at: now,
        text: text.to_string(),
    };
    notes.push(note.clone());
    save(&notes)?;
    Ok(note)
}

pub fn list(query: Option<&str>) -> Result<Vec<Note>> {
    let mut notes = load()?;
    if let Some(query) = query.filter(|q| !q.trim().is_empty()) {
        let query = query.to_lowercase();
        notes.retain(|n| n.text.to_lowercase().contains(&query));
    }
    Ok(notes)
}

pub fn remove(id: u64) -> Result<bool> {
    let mut notes = load()?;
    let len = notes.len();
    notes.retain(|n| n.id != id);
    if notes.len() != len {
        save(&notes)?;
        Ok(true)
    } else {
        Ok(false)
    }
}

pub fn context(query: &str, max_chars: usize) -> Result<String> {
    let notes = list(None)?;
    let query_terms: Vec<String> = query.split_whitespace().map(|w| w.to_lowercase()).collect();
    let mut ranked: Vec<(usize, &Note)> = notes
        .iter()
        .map(|note| {
            let text = note.text.to_lowercase();
            (
                query_terms
                    .iter()
                    .filter(|term| text.contains(term.as_str()))
                    .count(),
                note,
            )
        })
        .filter(|(score, _)| *score > 0)
        .collect();
    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.created_at.cmp(&a.1.created_at))
    });
    let mut out = String::new();
    for (_, note) in ranked.into_iter().take(8) {
        let entry = format!("- {}\n", note.text);
        if out.len() + entry.len() > max_chars {
            break;
        }
        out.push_str(&entry);
    }
    Ok(out)
}
