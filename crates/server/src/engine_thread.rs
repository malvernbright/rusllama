//! A dedicated OS thread that owns the loaded model.
//!
//! llama.cpp contexts are not `Send`, so all inference happens on this one thread; async
//! handlers talk to it over channels. The model is loaded on demand and unloaded after an
//! idle period so RusLlama uses (almost) no memory when you are not chatting.

use rusllama_engine::{Backend, ChatMessage, GenParams, GenStats, LoadOptions};
use std::path::PathBuf;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc::UnboundedSender;

#[derive(Debug, Clone)]
pub enum Event {
    Status(String),
    Sources(Vec<crate::web::Source>),
    Token(String),
    Done(GenStats),
    Error(String),
}

pub struct Job {
    pub path: PathBuf,
    /// Human-readable model label for status messages.
    pub label: String,
    pub messages: Vec<ChatMessage>,
    pub params: GenParams,
    pub events: UnboundedSender<Event>,
}

enum Cmd {
    Job(Box<Job>),
    Unload,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct Status {
    pub loaded_label: Option<String>,
    pub loaded_path: Option<String>,
    pub busy: bool,
    pub context: u32,
    /// Seconds until automatic unload (None when nothing is loaded or busy).
    pub unload_in_secs: Option<u64>,
}

#[derive(Clone)]
pub struct EngineHandle {
    tx: mpsc::Sender<Cmd>,
    status: Arc<Mutex<(Status, Option<Instant>)>>,
    idle: Duration,
}

impl EngineHandle {
    pub fn spawn(n_ctx: u32, n_threads: i32, idle: Duration, verbose: bool) -> Self {
        let (tx, rx) = mpsc::channel::<Cmd>();
        let status = Arc::new(Mutex::new((Status::default(), None::<Instant>)));
        let st = status.clone();
        std::thread::Builder::new()
            .name("rusllama-engine".into())
            .spawn(move || run(rx, st, n_ctx, n_threads, idle, verbose))
            .expect("failed to start engine thread");
        Self { tx, status, idle }
    }

    pub fn submit(&self, job: Job) {
        let events = job.events.clone();
        if self.tx.send(Cmd::Job(Box::new(job))).is_err() {
            let _ = events.send(Event::Error("engine thread is not running".into()));
        }
    }

    pub fn unload(&self) {
        let _ = self.tx.send(Cmd::Unload);
    }

    pub fn status(&self) -> Status {
        let g = self.status.lock().unwrap();
        let mut s = g.0.clone();
        if s.loaded_label.is_some() && !s.busy {
            if let Some(t) = g.1 {
                s.unload_in_secs = Some(self.idle.saturating_sub(t.elapsed()).as_secs());
            }
        }
        s
    }
}

fn run(
    rx: mpsc::Receiver<Cmd>,
    status: Arc<Mutex<(Status, Option<Instant>)>>,
    n_ctx: u32,
    n_threads: i32,
    idle: Duration,
    verbose: bool,
) {
    let mut current: Option<(PathBuf, Box<dyn Backend>)> = None;

    let set = |f: &dyn Fn(&mut Status, &mut Option<Instant>)| {
        let mut g = status.lock().unwrap();
        let (s, t) = &mut *g;
        f(s, t);
    };

    loop {
        let cmd = if current.is_some() {
            match rx.recv_timeout(idle) {
                Ok(c) => c,
                Err(RecvTimeoutError::Timeout) => {
                    current = None; // free the model's memory
                    set(&|s, t| {
                        *s = Status::default();
                        *t = None;
                    });
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match rx.recv() {
                Ok(c) => c,
                Err(_) => break,
            }
        };

        let job = match cmd {
            Cmd::Unload => {
                current = None;
                set(&|s, t| {
                    *s = Status::default();
                    *t = None;
                });
                continue;
            }
            Cmd::Job(j) => *j,
        };

        // (Re)load if a different model is requested.
        if current
            .as_ref()
            .map(|(p, _)| p != &job.path)
            .unwrap_or(true)
        {
            current = None; // drop the old model first so both are never in RAM together
            set(&|s, _| {
                *s = Status::default();
                s.busy = true;
            });
            let _ = job
                .events
                .send(Event::Status(format!("Loading {}…", job.label)));
            let hw_threads = n_threads;
            let opts = LoadOptions {
                n_ctx,
                n_threads: hw_threads,
                verbose,
            };
            let t0 = Instant::now();
            match rusllama_engine::load(&job.path, &opts) {
                Ok(b) => {
                    let ctx = b.context_len();
                    let label = job.label.clone();
                    let path = job.path.display().to_string();
                    let _ = job.events.send(Event::Status(format!(
                        "Loaded {} in {:.1}s",
                        job.label,
                        t0.elapsed().as_secs_f64()
                    )));
                    current = Some((job.path.clone(), b));
                    set(&|s, _| {
                        s.loaded_label = Some(label.clone());
                        s.loaded_path = Some(path.clone());
                        s.context = ctx;
                    });
                }
                Err(e) => {
                    set(&|s, _| *s = Status::default());
                    let _ = job
                        .events
                        .send(Event::Error(format!("could not load model: {e}")));
                    continue;
                }
            }
        }

        let (_, backend) = current.as_mut().unwrap();
        set(&|s, _| s.busy = true);
        let events = job.events.clone();
        let result = backend.chat(&job.messages, &job.params, &mut |piece| {
            // If the client went away, the send fails and generation stops.
            events.send(Event::Token(piece.to_string())).is_ok()
        });
        match result {
            Ok(stats) => {
                let _ = job.events.send(Event::Done(stats));
            }
            Err(e) => {
                let _ = job.events.send(Event::Error(e.to_string()));
            }
        }
        set(&|s, t| {
            s.busy = false;
            *t = Some(Instant::now());
        });
    }
}
