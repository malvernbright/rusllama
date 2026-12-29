//! `pull` for Hugging Face repositories that are not in the built-in catalog.

use anyhow::{anyhow, bail, Result};
use rusllama_hardware::HardwareProfile;
use rusllama_registry::GgufFile;

#[derive(Debug, PartialEq)]
struct Request {
    repo: String,
    /// A file name, a quantization such as `Q8_0`, or nothing.
    want: Option<String>,
}

/// Accepts `owner/repo`, `owner/repo:Q8_0`, `owner/repo/file.gguf`, `hf.co/...`,
/// full Hugging Face URLs, and `owner/Model.Q8_0.gguf` (read as repo `owner/Model-GGUF`).
fn parse(spec: &str) -> Result<Request> {
    let mut s = spec.trim().trim_start_matches("https://");
    for prefix in ["huggingface.co/", "hf.co/"] {
        s = s.strip_prefix(prefix).unwrap_or(s);
    }
    let s = s.split('?').next().unwrap_or(s).trim_end_matches('/');
    let parts: Vec<&str> = s.split('/').filter(|p| !p.is_empty()).collect();
    let (owner, name, want) = match parts.as_slice() {
        [owner, last] if last.to_ascii_lowercase().ends_with(".gguf") => {
            let stem = &last[..last.len() - ".gguf".len()];
            let model = match stem.rsplit_once('.') {
                Some((model, quant)) if quant.to_ascii_uppercase().contains('Q') => model,
                _ => stem,
            };
            (*owner, format!("{model}-GGUF"), Some(last.to_string()))
        }
        [owner, rest] => match rest.split_once(':') {
            Some((name, want)) => (*owner, name.to_string(), Some(want.to_string())),
            None => (*owner, rest.to_string(), None),
        },
        [owner, name, file] | [owner, name, "blob" | "resolve", _, file] => {
            (*owner, name.to_string(), Some(file.to_string()))
        }
        _ => bail!("use owner/repo:QUANT, for example owner/Model-GGUF:Q4_K_M"),
    };
    Ok(Request { repo: format!("{owner}/{name}"), want })
}

fn choose<'a>(files: &'a [GgufFile], want: Option<&str>) -> Option<&'a GgufFile> {
    let wanted = want.unwrap_or("Q4_K_M").to_ascii_lowercase();
    if wanted.ends_with(".gguf") {
        return files.iter().find(|f| f.path.to_ascii_lowercase() == wanted);
    }
    files.iter().find(|f| {
        let path = f.path.to_ascii_lowercase();
        path.ends_with(&format!(".{wanted}.gguf")) || path.ends_with(&format!("-{wanted}.gguf"))
    })
}

pub fn pull(spec: &str) -> Result<()> {
    let request = parse(spec)?;
    println!("Looking in huggingface.co/{}…", request.repo);
    let files = rusllama_registry::list_gguf_files(&request.repo)?;
    let file = choose(&files, request.want.as_deref()).ok_or_else(|| {
        if files.is_empty() {
            anyhow!("no single-file GGUF in {} (split files are not supported yet)", request.repo)
        } else {
            let names: Vec<String> = files
                .iter()
                .map(|f| format!("  {} ({:.1} GB)", f.path, f.size as f64 / 1e9))
                .collect();
            anyhow!("choose one of these files as {}/<file>:\n{}", request.repo, names.join("\n"))
        }
    })?;

    let hw = HardwareProfile::detect(false);
    let size_gb = file.size as f64 / 1e9;
    println!("File: {} ({size_gb:.2} GB)", file.path);
    if hw.free_disk_gb > 0.0 && hw.free_disk_gb < size_gb * 1.05 {
        bail!("not enough disk space: {:.1} GB free", hw.free_disk_gb);
    }
    // Weights plus roughly 1 GB for context and buffers.
    if size_gb + 1.0 > hw.memory.available_gb {
        eprintln!(
            "Warning: needs about {:.1} GB of RAM, but only {:.1} GB is available.",
            size_gb + 1.0,
            hw.memory.available_gb
        );
    }

    let mut on_progress = crate::progress_bar();
    let (_, already, verified, _) =
        rusllama_registry::fetch_gguf(&request.repo, &file.path, &mut on_progress)?;
    if already {
        println!("Already downloaded.");
    } else if !verified {
        println!("Note: no published checksum, so integrity was not verified.");
    }
    println!("Next: rusllama chat {}:{}", request.repo, file.path);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_the_usual_spellings() {
        let repo = "o/M-4B-GGUF";
        for (spec, want) in [
            ("o/M-4B-GGUF", None),
            ("hf.co/o/M-4B-GGUF:Q8_0", Some("Q8_0")),
            ("o/M-4B-GGUF/M-4B.Q8_0.gguf", Some("M-4B.Q8_0.gguf")),
            ("https://huggingface.co/o/M-4B-GGUF/blob/main/M-4B.Q8_0.gguf", Some("M-4B.Q8_0.gguf")),
            ("o/M-4B.Q8_0.gguf", Some("M-4B.Q8_0.gguf")),
        ] {
            let got = parse(spec).unwrap();
            assert_eq!((got.repo.as_str(), got.want.as_deref()), (repo, want), "{spec}");
        }
        assert!(parse("just-a-name/").is_err());
    }
}
