//! Model store + Hugging Face downloader (resumable, SHA-256 verified).

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub mod pull;

// ---------------------------------------------------------------- locations

/// `$RUSLLAMA_HOME` or `~/.rusllama`.
pub fn home() -> PathBuf {
    std::env::var_os("RUSLLAMA_HOME")
        .map(PathBuf::from)
        .or_else(|| dirs::home_dir().map(|h| h.join(".rusllama")))
        .unwrap_or_else(|| PathBuf::from(".rusllama"))
}

/// `$RUSLLAMA_HF_ENDPOINT`, `$HF_ENDPOINT`, or https://huggingface.co
pub fn endpoint() -> String {
    std::env::var("RUSLLAMA_HF_ENDPOINT")
        .or_else(|_| std::env::var("HF_ENDPOINT"))
        .unwrap_or_else(|_| "https://huggingface.co".into())
        .trim_end_matches('/')
        .to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSearchResult {
    pub id: String,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub likes: u64,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub pipeline_tag: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufFile {
    pub path: String,
    pub size: u64,
    pub sha256: Option<String>,
}

fn valid_hf_repo(repo: &str) -> bool {
    let parts: Vec<_> = repo.split('/').collect();
    parts.len() == 2
        && parts.iter().all(|part| {
            !part.is_empty()
                && *part != "."
                && *part != ".."
                && part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        })
}

/// List single-file GGUF candidates from a public or token-accessible Hugging Face repository.
pub fn list_gguf_files(repo: &str) -> Result<Vec<GgufFile>> {
    if !valid_hf_repo(repo) {
        bail!("repository must have the form owner/name");
    }
    let ep = endpoint();
    let url = format!("{ep}/api/models/{repo}/tree/main?recursive=false&expand=true");
    let mut request = agent().get(&url);
    if let Some(t) = token() {
        request = request.set("Authorization", &format!("Bearer {t}"));
    }
    let response = request
        .call()
        .map_err(|e| anyhow!("could not list files in {repo}: {e}"))?;
    let body = response
        .into_string()
        .context("could not read Hugging Face file listing")?;
    let entries: Vec<serde_json::Value> =
        serde_json::from_str(&body).context("unexpected Hugging Face file listing format")?;
    let mut files: Vec<GgufFile> = entries
        .iter()
        .filter_map(|item| {
            let path = item.get("path")?.as_str()?;
            let lower = path.to_ascii_lowercase();
            if !lower.ends_with(".gguf")
                || path.contains('/')
                || path.contains('\\')
                || lower.contains("mmproj")
                || lower.contains("projector")
                || lower.contains("adapter")
                || lower.contains("-mtp")
                || lower.contains("-of-")
            {
                return None;
            }
            let size = item
                .get("lfs")
                .and_then(|v| v.get("size"))
                .and_then(serde_json::Value::as_u64)
                .or_else(|| item.get("size").and_then(serde_json::Value::as_u64))?;
            let sha256 = item
                .get("lfs")
                .and_then(|v| v.get("oid"))
                .and_then(serde_json::Value::as_str)
                .filter(|s| looks_like_sha256(s))
                .map(str::to_string);
            Some(GgufFile {
                path: path.into(),
                size,
                sha256,
            })
        })
        .collect();
    files.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(files)
}

fn encode_file_path(file: &str) -> String {
    file.bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
                (b as char).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect()
}

/// Resolve one selected root-level GGUF file and download/register it in the local model store.
pub fn fetch_gguf(
    repo: &str,
    file: &str,
    progress: &mut dyn FnMut(Progress),
) -> Result<(PathBuf, bool, bool, String)> {
    if !valid_hf_repo(repo)
        || file.contains('/')
        || file.contains('\\')
        || !file.to_ascii_lowercase().ends_with(".gguf")
    {
        bail!("invalid GGUF repository or filename");
    }
    let listing = list_gguf_files(repo)?;
    let entry = listing
        .iter()
        .find(|candidate| candidate.path == file)
        .ok_or_else(|| anyhow!("{file} is not a selectable GGUF file in {repo}"))?;
    let verified = entry.sha256.is_some();
    let remote = RemoteFile {
        repo: repo.into(),
        file: file.into(),
        url: format!(
            "{}/{repo}/resolve/main/{}",
            endpoint(),
            encode_file_path(file)
        ),
        size: entry.size,
        sha256: entry.sha256.clone(),
    };
    let store = Store::open();
    let dest = store.path_for(repo, file);
    if dest.exists() {
        return Ok((
            dest,
            true,
            verified,
            entry.sha256.clone().unwrap_or_default(),
        ));
    }
    download(&remote, &dest, progress)?;
    let sha256 = sha256_file(&dest)?;
    store.save_meta(&Meta {
        model_id: repo.into(),
        model_name: repo.into(),
        quant: file.into(),
        repo: repo.into(),
        file: file.into(),
        size_bytes: entry.size,
        sha256: sha256.clone(),
    })?;
    Ok((dest, false, verified, sha256))
}

/// Search public Hugging Face repositories tagged for GGUF models.
pub fn search_gguf_models(query: &str, limit: usize) -> Result<Vec<ModelSearchResult>> {
    let query = query.trim();
    if query.is_empty() {
        return Ok(Vec::new());
    }
    let url = format!("{}/api/models", endpoint());
    let response = agent()
        .get(&url)
        .query("search", query)
        .query("filter", "gguf")
        .query("sort", "downloads")
        .query("direction", "-1")
        .query("limit", &limit.clamp(1, 50).to_string())
        .call()
        .map_err(|e| anyhow!("Hugging Face model search failed: {e}"))?;
    let body = response
        .into_string()
        .context("could not read Hugging Face model search response")?;
    serde_json::from_str(&body).context("Hugging Face returned an unexpected model search response")
}

fn token() -> Option<String> {
    std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty())
}

// -------------------------------------------------------------------- store

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Meta {
    pub model_id: String,
    pub model_name: String,
    pub quant: String,
    pub repo: String,
    pub file: String,
    pub size_bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone)]
pub struct LocalModel {
    pub meta: Meta,
    pub path: PathBuf,
    pub meta_path: PathBuf,
}

pub struct Store {
    root: PathBuf,
}

impl Store {
    pub fn open() -> Self {
        Store {
            root: home().join("models"),
        }
    }

    pub fn dir_for(&self, repo: &str) -> PathBuf {
        self.root.join(repo.replace('/', "__"))
    }

    pub fn path_for(&self, repo: &str, file: &str) -> PathBuf {
        self.dir_for(repo).join(file)
    }

    pub fn save_meta(&self, meta: &Meta) -> Result<()> {
        let p = self.path_for(&meta.repo, &meta.file);
        let mp = sidecar(&p);
        fs::write(mp, serde_json::to_string_pretty(meta)?)?;
        Ok(())
    }

    pub fn list(&self) -> Vec<LocalModel> {
        let mut out = Vec::new();
        let Ok(dirs) = fs::read_dir(&self.root) else {
            return out;
        };
        for d in dirs.flatten() {
            let Ok(files) = fs::read_dir(d.path()) else {
                continue;
            };
            for f in files.flatten() {
                let mp = f.path();
                if mp.extension().map_or(true, |e| e != "json") {
                    continue;
                }
                let Ok(s) = fs::read_to_string(&mp) else {
                    continue;
                };
                let Ok(meta) = serde_json::from_str::<Meta>(&s) else {
                    continue;
                };
                let path = self.path_for(&meta.repo, &meta.file);
                if path.exists() {
                    out.push(LocalModel {
                        meta,
                        path,
                        meta_path: mp,
                    });
                }
            }
        }
        out.sort_by(|a, b| {
            a.meta
                .model_id
                .cmp(&b.meta.model_id)
                .then(a.meta.quant.cmp(&b.meta.quant))
        });
        out
    }

    pub fn find(&self, model_id: &str, quant: Option<&str>) -> Vec<LocalModel> {
        self.list()
            .into_iter()
            .filter(|m| m.meta.model_id == model_id)
            .filter(|m| quant.map_or(true, |q| m.meta.quant.eq_ignore_ascii_case(q)))
            .collect()
    }

    pub fn remove(&self, m: &LocalModel) -> Result<()> {
        let _ = fs::remove_file(&m.path);
        let _ = fs::remove_file(part_path(&m.path));
        let _ = fs::remove_file(&m.meta_path);
        Ok(())
    }
}

fn sidecar(p: &Path) -> PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(".json");
    PathBuf::from(s)
}

fn part_path(p: &Path) -> PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(".part");
    PathBuf::from(s)
}

// ------------------------------------------------------------------- remote

#[derive(Debug, Clone)]
pub struct RemoteFile {
    pub repo: String,
    pub file: String,
    pub url: String,
    pub size: u64,
    pub sha256: Option<String>,
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .redirects(0) // redirects are followed manually so the token never leaves the HF host
        .timeout_connect(Duration::from_secs(15))
        .timeout_read(Duration::from_secs(30))
        .user_agent(concat!("rusllama/", env!("CARGO_PKG_VERSION")))
        .build()
}

fn host_of(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    rest.split('/').next().unwrap_or(rest)
}

fn absolutize(base: &str, loc: &str) -> String {
    if loc.starts_with("http://") || loc.starts_with("https://") {
        loc.to_string()
    } else if loc.starts_with('/') {
        let scheme = base.split("://").next().unwrap_or("https");
        format!("{scheme}://{}{loc}", host_of(base))
    } else {
        let dir = base.rsplit_once('/').map_or(base, |(d, _)| d);
        format!("{dir}/{loc}")
    }
}

fn looks_like_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Work out the exact file, size and SHA-256 for `wanted_file` in `repo`.
/// If the catalog's filename is wrong (404), look through the repo's GGUF
/// files for one matching `quant`.
pub fn resolve(repo: &str, wanted_file: &str, quant: &str) -> Result<RemoteFile> {
    let ep = endpoint();
    let a = agent();
    let url = format!("{ep}/{repo}/resolve/main/{wanted_file}");
    let mut req = a.head(&url);
    if let Some(t) = token() {
        req = req.set("Authorization", &format!("Bearer {t}"));
    }
    match req.call() {
        Ok(resp) => {
            let size = resp
                .header("x-linked-size")
                .or_else(|| resp.header("content-length"))
                .and_then(|v| v.parse::<u64>().ok())
                .ok_or_else(|| anyhow!("server did not report a file size"))?;
            let sha256 = resp
                .header("x-linked-etag")
                .or_else(|| resp.header("etag"))
                .map(|e| e.trim_matches(|c| c == '"' || c == 'W' || c == '/').to_string())
                .filter(|e| looks_like_sha256(e));
            Ok(RemoteFile { repo: repo.into(), file: wanted_file.into(), url, size, sha256 })
        }
        Err(ureq::Error::Status(404, _)) => resolve_by_listing(&a, &ep, repo, quant),
        Err(ureq::Error::Status(401, _)) | Err(ureq::Error::Status(403, _)) => bail!(
            "access denied for {repo} (gated or private model). Set HF_TOKEN to a Hugging Face access token."
        ),
        Err(e) => Err(anyhow!("could not reach {ep}: {e}")),
    }
}

fn resolve_by_listing(a: &ureq::Agent, ep: &str, repo: &str, quant: &str) -> Result<RemoteFile> {
    let url = format!("{ep}/api/models/{repo}/tree/main");
    let mut req = a.get(&url);
    if let Some(t) = token() {
        req = req.set("Authorization", &format!("Bearer {t}"));
    }
    let resp = req.call().map_err(|e| match e {
        ureq::Error::Status(404, _) => anyhow!("repo '{repo}' was not found on Hugging Face"),
        other => anyhow!("could not list files of {repo}: {other}"),
    })?;
    let body = resp.into_string().context("could not read file listing")?;
    let items: Vec<serde_json::Value> =
        serde_json::from_str(&body).context("unexpected file listing format")?;
    let q = quant.to_lowercase();
    let mut cands: Vec<(String, u64, Option<String>)> = items
        .iter()
        .filter_map(|it| {
            let path = it.get("path")?.as_str()?;
            let lower = path.to_lowercase();
            if !lower.ends_with(".gguf") || !lower.contains(&q) || lower.contains("-of-0") {
                return None;
            }
            let size = it
                .get("lfs")
                .and_then(|l| l.get("size"))
                .or_else(|| it.get("size"))?
                .as_u64()?;
            let sha = it
                .get("lfs")
                .and_then(|l| l.get("oid"))
                .and_then(|o| o.as_str())
                .map(String::from);
            Some((path.to_string(), size, sha))
        })
        .collect();
    cands.sort_by_key(|c| c.0.len());
    let (file, size, sha256) = cands
        .into_iter()
        .next()
        .ok_or_else(|| anyhow!("no single-file {quant} GGUF found in {repo}"))?;
    Ok(RemoteFile {
        repo: repo.into(),
        url: format!("{ep}/{repo}/resolve/main/{file}"),
        file,
        size,
        sha256: sha256.filter(|s| looks_like_sha256(s)),
    })
}

// ----------------------------------------------------------------- download

#[derive(Debug, Clone, Copy)]
pub struct Progress {
    pub downloaded: u64,
    pub total: u64,
    pub bytes_per_sec: f64,
    pub done: bool,
}

enum OpenErr {
    Status(u16),
    Net(String),
}

fn open(
    a: &ureq::Agent,
    start_url: &str,
    range_start: u64,
) -> std::result::Result<ureq::Response, OpenErr> {
    let ep_host = host_of(&endpoint()).to_string();
    let tok = token();
    let mut url = start_url.to_string();
    for _ in 0..6 {
        let mut req = a.get(&url);
        if range_start > 0 {
            req = req.set("Range", &format!("bytes={range_start}-"));
        }
        if let Some(t) = &tok {
            if host_of(&url) == ep_host {
                req = req.set("Authorization", &format!("Bearer {t}"));
            }
        }
        match req.call() {
            Ok(r) if (300..400).contains(&r.status()) => {
                let loc = r
                    .header("location")
                    .ok_or_else(|| OpenErr::Net("redirect without location".into()))?;
                url = absolutize(&url, loc);
            }
            Ok(r) => return Ok(r),
            Err(ureq::Error::Status(c, _)) => return Err(OpenErr::Status(c)),
            Err(e) => return Err(OpenErr::Net(e.to_string())),
        }
    }
    Err(OpenErr::Net("too many redirects".into()))
}

/// Download `remote` into `dest` (resuming `dest.part` if present) and verify SHA-256.
pub fn download(
    remote: &RemoteFile,
    dest: &Path,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<()> {
    if let Some(dir) = dest.parent() {
        fs::create_dir_all(dir)?;
    }
    let part = part_path(dest);
    let a = agent();
    let mut attempts = 0u32;

    loop {
        let mut start = fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        if start > remote.size {
            let _ = fs::remove_file(&part);
            start = 0;
        }
        if start == remote.size {
            break;
        }

        let resp = match open(&a, &remote.url, start) {
            Ok(r) => r,
            Err(OpenErr::Status(416)) => {
                let _ = fs::remove_file(&part);
                continue;
            }
            Err(OpenErr::Status(c)) => bail!("server returned HTTP {c} for {}", remote.file),
            Err(OpenErr::Net(e)) => {
                attempts += 1;
                if attempts > 5 {
                    bail!("network error: {e}");
                }
                eprintln!("\nnetwork error ({e}); retrying in {}s…", attempts * 2);
                std::thread::sleep(Duration::from_secs(attempts as u64 * 2));
                continue;
            }
        };

        // Server ignored the Range header → start over from zero.
        let mut file = if start > 0 && resp.status() == 206 {
            OpenOptions::new().append(true).open(&part)?
        } else {
            start = 0;
            File::create(&part)?
        };

        let mut reader = resp.into_reader();
        let mut buf = vec![0u8; 256 * 1024];
        let mut done = start;
        let t0 = Instant::now();
        let base = start;
        let mut broke = false;
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    file.write_all(&buf[..n])?;
                    done += n as u64;
                    let bps = (done - base) as f64 / t0.elapsed().as_secs_f64().max(0.001);
                    on_progress(Progress {
                        downloaded: done,
                        total: remote.size,
                        bytes_per_sec: bps,
                        done: false,
                    });
                }
                Err(e) => {
                    attempts += 1;
                    if attempts > 5 {
                        bail!("download interrupted: {e}");
                    }
                    eprintln!("\nconnection dropped ({e}); resuming in {}s…", attempts * 2);
                    std::thread::sleep(Duration::from_secs(attempts as u64 * 2));
                    broke = true;
                    break;
                }
            }
        }
        file.flush()?;
        drop(file);
        if broke {
            continue;
        }
        let got = fs::metadata(&part)?.len();
        if got == remote.size {
            break;
        }
        attempts += 1;
        if attempts > 5 {
            bail!("download ended early ({got} of {} bytes)", remote.size);
        }
    }

    on_progress(Progress {
        downloaded: remote.size,
        total: remote.size,
        bytes_per_sec: 0.0,
        done: true,
    });

    if let Some(expected) = &remote.sha256 {
        let actual = sha256_file(&part)?;
        if !actual.eq_ignore_ascii_case(expected) {
            let _ = fs::remove_file(&part);
            bail!("checksum mismatch (expected {expected}, got {actual}). The partial file was deleted; run pull again.");
        }
    }
    fs::rename(&part, dest)?;
    Ok(())
}

pub fn sha256_file(p: &Path) -> Result<String> {
    let mut f = File::open(p)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}

// ------------------------------------------------------ resolving local models

/// A model file on disk, ready to load.
#[derive(Debug, Clone)]
pub struct ModelRef {
    pub path: PathBuf,
    pub model_id: Option<String>,
    pub quant: Option<String>,
    /// Short human-readable name.
    pub label: String,
}

/// Accepts a path to a .gguf file, or a downloaded model: id, alias, or id:quant.
pub fn resolve_local(spec: &str) -> Result<ModelRef> {
    let p = Path::new(spec);
    if spec.ends_with(".gguf") && p.exists() {
        let label = p
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| spec.into());
        return Ok(ModelRef {
            path: p.to_path_buf(),
            model_id: None,
            quant: None,
            label,
        });
    }
    let store = Store::open();
    if let Some(model) = store
        .list()
        .into_iter()
        .find(|m| format!("{}:{}", m.meta.model_id, m.meta.quant) == spec)
    {
        return Ok(ModelRef {
            path: model.path,
            model_id: Some(model.meta.model_id),
            quant: Some(model.meta.quant.clone()),
            label: format!("{} ({})", model.meta.model_name, model.meta.quant),
        });
    }
    let (name, q) = rusllama_catalog::split_spec(spec);
    let models = rusllama_catalog::load();
    let id = match rusllama_catalog::find(&models, &name).as_slice() {
        [m] => m.id.clone(),
        _ => name.clone(),
    };
    match store.find(&id, q.as_deref()).first() {
        Some(m) => Ok(ModelRef {
            path: m.path.clone(),
            model_id: Some(m.meta.model_id.clone()),
            quant: Some(m.meta.quant.clone()),
            label: format!("{} ({})", m.meta.model_name, m.meta.quant),
        }),
        None => bail!(
            "'{spec}' is not downloaded. Run `rusllama pull {spec}` first (see `rusllama list`)."
        ),
    }
}
