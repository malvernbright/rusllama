//! RusLlama server: OpenAI-compatible API + a tiny embedded web UI.

mod engine_thread;
mod mcp;
pub mod web;

use anyhow::Result;
use axum::extract::{DefaultBodyLimit, Query, Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use engine_thread::{EngineHandle, Event, Job};
use rusllama_engine::{ChatMessage, GenParams, GenStats};
use rusllama_hardware::HardwareProfile;
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::{Stream, StreamExt};

pub struct Config {
    pub host: String,
    pub port: u16,
    pub ctx: u32,
    pub threads: i32,
    pub idle: Duration,
    /// Allow the optional web-search grounding feature.
    pub web: bool,
    pub verbose: bool,
}

#[derive(Clone)]
struct AppState {
    engine: EngineHandle,
    cfg: Arc<Config>,
    pulling: Arc<AtomicBool>,
    counter: Arc<AtomicU64>,
}

pub fn run(cfg: Config) -> Result<()> {
    // Two async workers are plenty: inference runs on its own thread.
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    rt.block_on(serve(cfg))
}

async fn serve(cfg: Config) -> Result<()> {
    let engine = EngineHandle::spawn(cfg.ctx, cfg.threads, cfg.idle, cfg.verbose);
    let loopback = matches!(cfg.host.as_str(), "127.0.0.1" | "localhost" | "::1");
    let state = AppState {
        engine,
        cfg: Arc::new(cfg),
        pulling: Arc::new(AtomicBool::new(false)),
        counter: Arc::new(AtomicU64::new(1)),
    };
    let app = router(state.clone());
    let listener = tokio::net::TcpListener::bind((state.cfg.host.as_str(), state.cfg.port)).await?;
    let addr = listener.local_addr()?;
    println!("RusLlama server listening on http://{addr}");
    println!("  Web UI:  http://{addr}/");
    println!("  OpenAI-compatible API:  http://{addr}/v1  (chat/completions, models)");
    println!(
        "  Model unloads after {}s idle · web search: {}",
        state.cfg.idle.as_secs(),
        if state.cfg.web {
            web::provider_name()
        } else {
            "disabled"
        }
    );
    if !loopback {
        println!("  WARNING: listening on a non-local address with no authentication.");
    }
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}

fn router(state: AppState) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/api/status", get(api_status))
        .route("/api/system", get(api_system))
        .route("/api/models", get(api_models))
        .route("/api/model-search", get(api_model_search))
        .route("/api/model-files", get(api_model_files))
        .route("/api/project/read", get(api_project_read))
        .route(
            "/api/attachment/extract",
            post(api_attachment_extract).layer(DefaultBodyLimit::max(12 * 1024 * 1024)),
        )
        .route("/api/integrations/mcp", get(api_mcp_list).post(api_mcp_add))
        .route(
            "/api/integrations/mcp/{name}",
            axum::routing::delete(api_mcp_remove),
        )
        .route("/api/integrations/mcp/{name}/tools", get(api_mcp_tools))
        .route("/api/pull", post(api_pull))
        .route("/api/pull-remote", post(api_pull_remote))
        .route("/api/unload", post(api_unload))
        .route("/api/chat", post(api_chat))
        .route("/v1/models", get(v1_models))
        .route("/v1/chat/completions", post(v1_chat))
        .layer(middleware::from_fn_with_state(state.clone(), guard))
        .with_state(state)
}

// ---------------------------------------------------------------- security

fn host_only(h: &str) -> &str {
    if let Some(rest) = h.strip_prefix('[') {
        return rest.split(']').next().unwrap_or(rest);
    }
    h.split(':').next().unwrap_or(h)
}

/// Blocks DNS-rebinding and cross-site requests to the local server: the Host header must be a
/// local name (unless the user bound to a non-local address) and any Origin must match Host.
async fn guard(State(st): State<AppState>, req: Request, next: Next) -> Response {
    let loopback = matches!(st.cfg.host.as_str(), "127.0.0.1" | "localhost" | "::1");
    let host = req
        .headers()
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if loopback && !matches!(host_only(host), "localhost" | "127.0.0.1" | "::1") {
        return api_error(StatusCode::FORBIDDEN, "unexpected Host header");
    }
    if let Some(origin) = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
    {
        let o = origin.split_once("://").map_or(origin, |(_, r)| r);
        if o != host {
            return api_error(
                StatusCode::FORBIDDEN,
                "cross-origin requests are not allowed",
            );
        }
    }
    next.run(req).await
}

fn api_error(code: StatusCode, msg: &str) -> Response {
    (
        code,
        Json(json!({"error": {"message": msg, "type": "invalid_request_error"}})),
    )
        .into_response()
}

struct ApiError(StatusCode, String);
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        api_error(self.0, &self.1)
    }
}

// ----------------------------------------------------------------- basics

async fn index() -> Html<&'static str> {
    Html(include_str!("../ui/index.html"))
}

async fn api_status(State(st): State<AppState>) -> Json<Value> {
    Json(json!({"engine": st.engine.status()}))
}

async fn api_system(State(st): State<AppState>) -> Json<Value> {
    let hw = tokio::task::spawn_blocking(|| HardwareProfile::detect(false))
        .await
        .ok();
    Json(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "hardware": hw,
        "engine": st.engine.status(),
        "web": {"enabled": st.cfg.web, "provider": web::provider_name()},
        "home": rusllama_registry::home().display().to_string(),
    }))
}

fn ensure_local_settings(st: &AppState) -> Result<(), ApiError> {
    if matches!(st.cfg.host.as_str(), "127.0.0.1" | "localhost" | "::1") {
        Ok(())
    } else {
        Err(ApiError(
            StatusCode::FORBIDDEN,
            "this feature is available only when the server is bound to loopback".into(),
        ))
    }
}

async fn api_mcp_list(State(st): State<AppState>) -> Result<Json<Value>, ApiError> {
    ensure_local_settings(&st)?;
    let servers = mcp::list()
        .map_err(|error| ApiError(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?;
    Ok(Json(json!({"servers": servers})))
}

#[derive(Deserialize)]
struct McpAddReq {
    name: String,
    #[serde(default = "mcp_default_service")]
    service: String,
    command: String,
    #[serde(default)]
    args: Vec<String>,
}

fn mcp_default_service() -> String {
    "MCP".into()
}

async fn api_mcp_add(
    State(st): State<AppState>,
    Json(req): Json<McpAddReq>,
) -> Result<Json<Value>, ApiError> {
    ensure_local_settings(&st)?;
    mcp::add(mcp::Server {
        name: req.name,
        service: req.service,
        command: req.command,
        args: req.args,
    })
    .map_err(|error| ApiError(StatusCode::BAD_REQUEST, error.to_string()))?;
    let servers = mcp::list()
        .map_err(|error| ApiError(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?;
    Ok(Json(json!({"servers": servers})))
}

async fn api_mcp_tools(
    State(st): State<AppState>,
    axum::extract::Path(name): axum::extract::Path<String>,
) -> Result<Json<Value>, ApiError> {
    ensure_local_settings(&st)?;
    let result = tokio::task::spawn_blocking(move || agent::mcp::tools(&name))
        .await
        .map_err(|error| ApiError(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?
        .map_err(|error| ApiError(StatusCode::BAD_GATEWAY, error.to_string()))?;
    Ok(Json(result))
}

async fn api_mcp_remove(
    State(st): State<AppState>,
    axum::extract::Path(name): axum::extract::Path<String>,
) -> Result<Json<Value>, ApiError> {
    ensure_local_settings(&st)?;
    if !mcp::remove(&name)
        .map_err(|error| ApiError(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?
    {
        return Err(ApiError(
            StatusCode::NOT_FOUND,
            "MCP connection not found".into(),
        ));
    }
    let servers = mcp::list()
        .map_err(|error| ApiError(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()))?;
    Ok(Json(json!({"servers": servers})))
}

async fn api_models(State(st): State<AppState>) -> Json<Value> {
    let v = tokio::task::spawn_blocking(|| {
        let hw = HardwareProfile::detect(false);
        let store = rusllama_registry::Store::open();
        let local = store.list();
        let models = rusllama_catalog::load();
        let recs = rusllama_fit::recommend(&models, &hw, &rusllama_fit::FitOptions::default());
        let downloaded: Vec<Value> = local
            .iter()
            .map(|m| {
                json!({
                    "spec": format!("{}:{}", m.meta.model_id, m.meta.quant),
                    "id": m.meta.model_id, "name": m.meta.model_name,
                    "quant": m.meta.quant, "size_bytes": m.meta.size_bytes,
                })
            })
            .collect();
        let recommended: Vec<Value> = recs
            .iter()
            .take(8)
            .map(|e| {
                let mut v = serde_json::to_value(e).unwrap_or(Value::Null);
                v["downloaded"] = json!(local
                    .iter()
                    .any(|m| m.meta.model_id == e.model_id && m.meta.quant == e.quant));
                v["spec"] = json!(format!("{}:{}", e.model_id, e.quant));
                v
            })
            .collect();
        json!({"downloaded": downloaded, "recommended": recommended})
    })
    .await
    .unwrap_or_else(|_| json!({"downloaded": [], "recommended": []}));
    let mut v = v;
    v["engine"] = serde_json::to_value(st.engine.status()).unwrap_or(Value::Null);
    Json(v)
}

#[derive(Deserialize)]
struct ModelSearchQuery {
    q: Option<String>,
    limit: Option<usize>,
}

async fn api_model_search(Query(params): Query<ModelSearchQuery>) -> Result<Json<Value>, ApiError> {
    let query = params.q.unwrap_or_default();
    if query.trim().is_empty() {
        return Ok(Json(json!({"models": []})));
    }
    let limit = params.limit.unwrap_or(20).clamp(1, 50);
    let models =
        tokio::task::spawn_blocking(move || rusllama_registry::search_gguf_models(&query, limit))
            .await
            .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
            .map_err(|e| ApiError(StatusCode::BAD_GATEWAY, e.to_string()))?;
    Ok(Json(json!({"models": models})))
}

#[derive(Deserialize)]
struct ModelFilesQuery {
    repo: String,
}

async fn api_model_files(Query(query): Query<ModelFilesQuery>) -> Result<Json<Value>, ApiError> {
    let files =
        tokio::task::spawn_blocking(move || rusllama_registry::list_gguf_files(&query.repo))
            .await
            .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
            .map_err(|e| ApiError(StatusCode::BAD_GATEWAY, e.to_string()))?;
    Ok(Json(json!({"files": files})))
}

#[derive(Deserialize)]
struct ProjectReadQuery {
    path: String,
}

async fn api_project_read(
    State(st): State<AppState>,
    Query(query): Query<ProjectReadQuery>,
) -> Result<Json<Value>, ApiError> {
    ensure_local_settings(&st)?;
    let path = query.path;
    let result = tokio::task::spawn_blocking(move || -> Result<(String, String)> {
        use std::path::Component;

        let relative = std::path::Path::new(&path);
        if relative.as_os_str().is_empty()
            || relative.is_absolute()
            || relative
                .components()
                .any(|part| !matches!(part, Component::Normal(_)))
        {
            anyhow::bail!("path must be a non-empty project-relative file path");
        }
        let root = std::env::current_dir()?.canonicalize()?;
        let target = root.join(relative).canonicalize()?;
        if !target.starts_with(&root) || !target.is_file() {
            anyhow::bail!("file must be inside the project directory");
        }
        let metadata = std::fs::metadata(&target)?;
        const MAX_PROJECT_FILE_BYTES: u64 = 256 * 1024;
        if metadata.len() > MAX_PROJECT_FILE_BYTES {
            anyhow::bail!("file exceeds the 256 KiB project context limit");
        }
        let content = std::fs::read_to_string(&target)
            .map_err(|_| anyhow::anyhow!("file is not valid UTF-8 text"))?;
        let display = target.strip_prefix(&root)?.to_string_lossy().into_owned();
        Ok((display, content))
    })
    .await
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| ApiError(StatusCode::BAD_REQUEST, e.to_string()))?;
    Ok(Json(json!({"path": result.0, "content": result.1})))
}

#[derive(Deserialize)]
struct AttachmentReq {
    name: String,
    data_base64: String,
}

static ATTACHMENT_ID: AtomicU64 = AtomicU64::new(1);

async fn api_attachment_extract(Json(req): Json<AttachmentReq>) -> Result<Json<Value>, ApiError> {
    use base64::Engine;

    let ext = std::path::Path::new(&req.name)
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let allowed_text = [
        "txt", "md", "markdown", "rst", "csv", "tsv", "json", "yaml", "yml", "toml", "xml", "html",
        "htm", "log", "rs", "py", "js", "jsx", "ts", "tsx", "css", "scss", "sql", "sh", "bash",
        "c", "h", "cpp", "hpp", "go", "java", "kt", "swift", "rb", "php",
    ];
    let allowed_docs = ["pdf", "docx", "odt", "pptx"];
    if !allowed_text.contains(&ext.as_str()) && !allowed_docs.contains(&ext.as_str()) {
        return Err(ApiError(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "choose a supported text, PDF, or Office document".into(),
        ));
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(req.data_base64)
        .map_err(|e| {
            ApiError(
                StatusCode::BAD_REQUEST,
                format!("invalid attachment data: {e}"),
            )
        })?;
    const MAX_ATTACHMENT_BYTES: usize = 8 * 1024 * 1024;
    if bytes.len() > MAX_ATTACHMENT_BYTES {
        return Err(ApiError(
            StatusCode::PAYLOAD_TOO_LARGE,
            "attachments are limited to 8 MiB".into(),
        ));
    }
    let id = ATTACHMENT_ID.fetch_add(1, Ordering::Relaxed);
    let result = tokio::task::spawn_blocking(move || -> Result<String> {
        if allowed_text.contains(&ext.as_str()) {
            let text = String::from_utf8(bytes)
                .map_err(|_| anyhow::anyhow!("selected file is not UTF-8 text"))?;
            anyhow::ensure!(
                text.len() <= 512 * 1024,
                "extracted text exceeds the 512 KiB context limit"
            );
            return Ok(text);
        }
        let temp =
            std::env::temp_dir().join(format!("rusllama-attach-{}-{id}.{ext}", std::process::id()));
        std::fs::write(&temp, bytes)?;
        let output = if ext == "pdf" {
            std::process::Command::new("pdftotext")
                .args(["-layout"])
                .arg(&temp)
                .arg("-")
                .output()
        } else {
            std::process::Command::new("pandoc")
                .arg(&temp)
                .args(["-t", "plain", "-o", "-"])
                .output()
        };
        let _ = std::fs::remove_file(&temp);
        let output = output
            .map_err(|e| anyhow::anyhow!("document text extraction tool unavailable: {e}"))?;
        anyhow::ensure!(
            output.status.success(),
            "document text extraction failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        anyhow::ensure!(
            output.stdout.len() <= 512 * 1024,
            "extracted text exceeds the 512 KiB context limit"
        );
        String::from_utf8(output.stdout).map_err(Into::into)
    })
    .await
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| ApiError(StatusCode::BAD_REQUEST, e.to_string()))?;
    let name = std::path::Path::new(&req.name)
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("attachment")
        .chars()
        .filter(|ch| !ch.is_control())
        .take(200)
        .collect::<String>();
    Ok(Json(json!({"name": name, "content": result})))
}

async fn api_unload(State(st): State<AppState>) -> Json<Value> {
    st.engine.unload();
    Json(json!({"ok": true}))
}

// ------------------------------------------------------------------- chat

fn stats_json(s: &GenStats) -> Value {
    json!({
        "prompt_tokens": s.prompt_tokens, "reused_tokens": s.reused_tokens,
        "gen_tokens": s.gen_tokens, "prompt_tps": s.prompt_tps(), "gen_tps": s.gen_tps(),
        "truncated": s.truncated,
    })
}

struct ChatInput {
    model: Option<String>,
    messages: Vec<ChatMessage>,
    params: GenParams,
    web_search: bool,
    mode: UiMode,
}

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum UiMode {
    #[default]
    Chat,
    Project,
}

/// Resolve the model, then start the pipeline (date injection, optional web grounding,
/// inference). Returns a stream of engine events.
fn start_chat(st: &AppState, input: ChatInput) -> Result<UnboundedReceiver<Event>, ApiError> {
    if input.messages.is_empty() {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "messages must not be empty".into(),
        ));
    }
    let spec = match input.model.filter(|m| !m.trim().is_empty()) {
        Some(m) => m,
        None => {
            // default: the loaded model, else the first downloaded one
            let status = st.engine.status();
            match status.loaded_path {
                Some(p) => p,
                None => rusllama_registry::Store::open()
                    .list()
                    .first()
                    .map(|m| format!("{}:{}", m.meta.model_id, m.meta.quant))
                    .ok_or_else(|| {
                        ApiError(
                            StatusCode::NOT_FOUND,
                            "no models downloaded; run `rusllama pull`".into(),
                        )
                    })?,
            }
        }
    };
    let model = rusllama_registry::resolve_local(&spec)
        .map_err(|e| ApiError(StatusCode::NOT_FOUND, e.to_string()))?;

    let (tx, rx) = unbounded_channel::<Event>();
    let engine = st.engine.clone();
    let web_on = st.cfg.web && input.web_search;
    let mut messages = input.messages;
    let params = input.params;
    let mode_note = match input.mode {
        UiMode::Chat => None,
        UiMode::Project => {
            let root = std::env::current_dir()
                .map(|path| path.display().to_string())
                .unwrap_or_else(|_| "the server working directory".to_string());
            Some(format!(
                "You are in project mode for the project rooted at {root}. Help with software engineering tasks using only files and context supplied in the conversation. Do not claim to inspect, edit, or run project files unless a tool actually provides that capability."
            ))
        }
    };
    // web text is capped relative to the context window so it never crowds out the conversation
    let budget = (st.cfg.ctx as usize) * 5 / 4;

    tokio::spawn(async move {
        // 1. The model cannot know today's date; tell it (stable within a day, so the KV cache survives).
        let today = web::today();
        let date_note = format!("The current date is {today}.");
        let system_note = mode_note
            .map(|note| format!("{note}\n\n{date_note}"))
            .unwrap_or(date_note);
        match messages.iter_mut().find(|m| m.role == "system") {
            Some(sys) => sys.content = format!("{}\n\n{system_note}", sys.content),
            None => messages.insert(
                0,
                ChatMessage::system(&format!("You are a helpful assistant. {system_note}")),
            ),
        }

        // 2. Optional web grounding of the last user question.
        if web_on {
            if let Some(idx) = messages.iter().rposition(|m| m.role == "user") {
                let question = messages[idx].content.clone();
                let _ = tx.send(Event::Status("Searching the web…".into()));
                let q = question.clone();
                match tokio::task::spawn_blocking(move || gather_web_context(&q)).await {
                    Ok(Ok((sources, pages))) => {
                        messages[idx].content =
                            web::grounded_prompt(&question, &sources, &pages, &today, budget);
                        let _ = tx.send(Event::Sources(sources));
                    }
                    Ok(Err(e)) => {
                        let _ = tx.send(Event::Status(format!(
                            "Web search unavailable ({e}); answering without it."
                        )));
                    }
                    Err(_) => {}
                }
            }
        }

        engine.submit(Job {
            path: model.path,
            label: model.label,
            messages,
            params,
            events: tx,
        });
    });
    Ok(rx)
}

fn gather_web_context(question: &str) -> Result<(Vec<web::Source>, Vec<(usize, String)>)> {
    let query: String = question.chars().take(200).collect();
    let sources = web::search(&query, 5)?;
    // read the top two pages in parallel; failures are fine, snippets still work
    let pages: Vec<(usize, String)> = std::thread::scope(|s| {
        let handles: Vec<_> = sources
            .iter()
            .take(2)
            .enumerate()
            .map(|(i, src)| {
                let url = src.url.clone();
                s.spawn(move || {
                    web::fetch_text(&url, 1200)
                        .ok()
                        .filter(|t| t.len() > 200)
                        .map(|t| (i, t))
                })
            })
            .collect();
        handles
            .into_iter()
            .filter_map(|h| h.join().ok().flatten())
            .collect()
    });
    Ok((sources, pages))
}

fn to_sse<S>(s: S) -> Sse<impl Stream<Item = Result<SseEvent, Infallible>>>
where
    S: Stream<Item = Result<SseEvent, Infallible>> + Send + 'static,
{
    Sse::new(s).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

#[derive(Deserialize)]
struct UiMessage {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct UiChatReq {
    model: Option<String>,
    messages: Vec<UiMessage>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    max_tokens: Option<usize>,
    #[serde(default)]
    web_search: bool,
    #[serde(default)]
    mode: UiMode,
}

async fn api_chat(
    State(st): State<AppState>,
    Json(req): Json<UiChatReq>,
) -> Result<impl IntoResponse, ApiError> {
    let params = GenParams {
        max_tokens: req.max_tokens.unwrap_or(1024).clamp(1, 16384),
        temperature: req.temperature.unwrap_or(0.7).clamp(0.0, 2.0),
        top_p: req.top_p.unwrap_or(0.95).clamp(0.05, 1.0),
        ..Default::default()
    };
    let rx = start_chat(
        &st,
        ChatInput {
            model: req.model,
            messages: req
                .messages
                .into_iter()
                .map(|m| ChatMessage::new(&m.role, &m.content))
                .collect(),
            params,
            web_search: req.web_search,
            mode: req.mode,
        },
    )?;
    let stream = UnboundedReceiverStream::new(rx).map(|ev| {
        let v = match ev {
            Event::Status(t) => json!({"type": "status", "text": t}),
            Event::Sources(s) => json!({"type": "sources", "sources": s}),
            Event::Token(t) => json!({"type": "token", "text": t}),
            Event::Done(s) => json!({"type": "done", "stats": stats_json(&s)}),
            Event::Error(e) => json!({"type": "error", "message": e}),
        };
        Ok(SseEvent::default().data(v.to_string()))
    });
    Ok(to_sse(stream))
}

// ---------------------------------------------------------------- pull

#[derive(Deserialize)]
struct PullReq {
    model: Option<String>,
}

async fn api_pull(
    State(st): State<AppState>,
    Json(req): Json<PullReq>,
) -> Result<impl IntoResponse, ApiError> {
    if st.pulling.swap(true, Ordering::SeqCst) {
        return Err(ApiError(
            StatusCode::CONFLICT,
            "another download is already in progress".into(),
        ));
    }
    let (tx, rx) = unbounded_channel::<Value>();
    let flag = st.pulling.clone();
    tokio::task::spawn_blocking(move || {
        let run = || -> Result<()> {
            use rusllama_registry::pull as rp;
            let hw = HardwareProfile::detect(false);
            let plan = rp::plan(req.model.as_deref(), &hw)?;
            let _ = tx.send(json!({"type": "plan", "name": plan.model.name, "quant": plan.quant,
                "ram_gb": plan.est.total_gb, "tok_s": plan.est.tok_s, "fit": plan.est.level.label()}));
            let remote = rp::locate(&plan)?;
            let _ = tx.send(json!({"type": "file", "file": remote.file, "size": remote.size}));
            let mut last = std::time::Instant::now() - Duration::from_secs(1);
            let txp = tx.clone();
            let mut on_progress = move |p: rusllama_registry::Progress| {
                if p.done || last.elapsed() >= Duration::from_millis(200) {
                    last = std::time::Instant::now();
                    let _ = txp.send(json!({"type": if p.done {"verifying"} else {"progress"},
                        "downloaded": p.downloaded, "total": p.total, "bps": p.bytes_per_sec}));
                }
            };
            let done = rp::fetch(&plan, &remote, &hw, &mut on_progress)?;
            let _ = tx.send(
                json!({"type": "done", "already": done.already_present, "verified": done.verified,
                "spec": format!("{}:{}", plan.model.id, plan.quant)}),
            );
            Ok(())
        };
        if let Err(e) = run() {
            let _ = tx.send(json!({"type": "error", "message": e.to_string()}));
        }
        flag.store(false, Ordering::SeqCst);
    });
    let stream = UnboundedReceiverStream::new(rx)
        .map(|v| Ok::<_, Infallible>(SseEvent::default().data(v.to_string())));
    Ok(to_sse(stream))
}

#[derive(Deserialize)]
struct RemotePullReq {
    repo: String,
    file: String,
}

async fn api_pull_remote(
    State(st): State<AppState>,
    Json(req): Json<RemotePullReq>,
) -> Result<impl IntoResponse, ApiError> {
    if st.pulling.swap(true, Ordering::SeqCst) {
        return Err(ApiError(
            StatusCode::CONFLICT,
            "another download is already in progress".into(),
        ));
    }
    let (tx, rx) = unbounded_channel::<Value>();
    let flag = st.pulling.clone();
    tokio::task::spawn_blocking(move || {
        let run = || -> Result<()> {
            let _ = tx.send(json!({"type":"file","file":req.file}));
            let txp = tx.clone();
            let mut last = std::time::Instant::now() - Duration::from_secs(1);
            let mut progress = move |p: rusllama_registry::Progress| {
                if p.done || last.elapsed() >= Duration::from_millis(200) {
                    last = std::time::Instant::now();
                    let _ = txp.send(json!({
                        "type": if p.done {"verifying"} else {"progress"},
                        "downloaded": p.downloaded, "total": p.total, "bps": p.bytes_per_sec
                    }));
                }
            };
            let hw = HardwareProfile::detect(false);
            if hw.free_disk_gb > 0.0 {
                let files = rusllama_registry::list_gguf_files(&req.repo)?;
                let size = files
                    .iter()
                    .find(|f| f.path == req.file)
                    .ok_or_else(|| anyhow::anyhow!("selected GGUF file is no longer available"))?
                    .size;
                let needed_gb = size as f64 / 1e9 * 1.05;
                anyhow::ensure!(
                    hw.free_disk_gb >= needed_gb,
                    "not enough disk space: need about {needed_gb:.1} GB, {:.1} GB available",
                    hw.free_disk_gb
                );
            }
            let (path, already, verified, sha256) =
                rusllama_registry::fetch_gguf(&req.repo, &req.file, &mut progress)?;
            let spec = format!("{}:{}", req.repo, req.file);
            let _ = tx.send(json!({"type":"done","already":already,"verified":verified,"sha256":sha256,"spec":spec,"path":path.display().to_string()}));
            Ok(())
        };
        if let Err(error) = run() {
            let _ = tx.send(json!({"type":"error","message":error.to_string()}));
        }
        flag.store(false, Ordering::SeqCst);
    });
    let stream = UnboundedReceiverStream::new(rx)
        .map(|v| Ok::<_, Infallible>(SseEvent::default().data(v.to_string())));
    Ok(to_sse(stream))
}

// ------------------------------------------------------ OpenAI-compatible

async fn v1_models() -> Json<Value> {
    let data: Vec<Value> = rusllama_registry::Store::open()
        .list()
        .iter()
        .map(|m| {
            json!({"id": format!("{}:{}", m.meta.model_id, m.meta.quant), "object": "model",
                        "created": 0, "owned_by": "rusllama"})
        })
        .collect();
    Json(json!({"object": "list", "data": data}))
}

#[derive(Deserialize)]
struct OaMessage {
    role: String,
    #[serde(default)]
    content: Value,
}

#[derive(Deserialize)]
struct OaReq {
    model: Option<String>,
    messages: Vec<OaMessage>,
    stream: Option<bool>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    seed: Option<u32>,
    /// RusLlama extension: ground the answer in a web search.
    web_search: Option<bool>,
}

fn content_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

async fn v1_chat(State(st): State<AppState>, Json(req): Json<OaReq>) -> Result<Response, ApiError> {
    let id = format!(
        "chatcmpl-{}-{}",
        now_secs(),
        st.counter.fetch_add(1, Ordering::Relaxed)
    );
    let model_name = req.model.clone().unwrap_or_else(|| "rusllama".into());
    let params = GenParams {
        max_tokens: req
            .max_tokens
            .or(req.max_completion_tokens)
            .unwrap_or(1024)
            .clamp(1, 16384),
        temperature: req.temperature.unwrap_or(0.7).clamp(0.0, 2.0),
        top_p: req.top_p.unwrap_or(0.95).clamp(0.05, 1.0),
        seed: req.seed.unwrap_or(1234),
    };
    let messages = req
        .messages
        .iter()
        .map(|m| {
            let role = if m.role == "developer" {
                "system"
            } else {
                m.role.as_str()
            };
            ChatMessage::new(role, &content_text(&m.content))
        })
        .collect();
    let rx = start_chat(
        &st,
        ChatInput {
            model: req.model,
            messages,
            params,
            web_search: req.web_search.unwrap_or(false),
            mode: UiMode::Chat,
        },
    )?;

    let created = now_secs();
    if req.stream.unwrap_or(false) {
        // A forwarding task turns engine events into OpenAI chunks. If the client disconnects,
        // sending fails, the task ends, and dropping `rx` stops generation.
        let (otx, orx) = unbounded_channel::<String>();
        let (id2, model2) = (id.clone(), model_name.clone());
        tokio::spawn(async move {
            let chunk = |delta: Value, finish: Value| {
                json!({"id": id2, "object": "chat.completion.chunk", "created": created, "model": model2,
                       "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
                .to_string()
            };
            let mut rx = rx;
            if otx
                .send(chunk(
                    json!({"role": "assistant", "content": ""}),
                    Value::Null,
                ))
                .is_err()
            {
                return;
            }
            while let Some(ev) = rx.recv().await {
                let out: Vec<String> = match ev {
                    Event::Token(t) => vec![chunk(json!({"content": t}), Value::Null)],
                    Event::Done(s) => vec![
                        chunk(
                            json!({}),
                            json!(if s.truncated { "length" } else { "stop" }),
                        ),
                        "[DONE]".to_string(),
                    ],
                    Event::Error(e) => vec![
                        json!({"error": {"message": e, "type": "server_error"}}).to_string(),
                        "[DONE]".to_string(),
                    ],
                    _ => vec![],
                };
                for d in out {
                    if otx.send(d).is_err() {
                        return;
                    }
                }
            }
        });
        let stream = UnboundedReceiverStream::new(orx)
            .map(|d| Ok::<_, Infallible>(SseEvent::default().data(d)));
        return Ok(to_sse(stream).into_response());
    }

    // non-streaming: collect everything
    let mut rx = rx;
    let mut text = String::new();
    let mut stats: Option<GenStats> = None;
    while let Some(ev) = rx.recv().await {
        match ev {
            Event::Token(t) => text.push_str(&t),
            Event::Done(s) => {
                stats = Some(s);
                break;
            }
            Event::Error(e) => return Err(ApiError(StatusCode::INTERNAL_SERVER_ERROR, e)),
            _ => {}
        }
    }
    let s = stats.unwrap_or_default();
    Ok(Json(json!({
        "id": id, "object": "chat.completion", "created": created, "model": model_name,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text.trim()},
                     "finish_reason": if s.truncated {"length"} else {"stop"}}],
        "usage": {"prompt_tokens": s.prompt_tokens, "completion_tokens": s.gen_tokens,
                  "total_tokens": s.prompt_tokens + s.gen_tokens},
    }))
    .into_response())
}
