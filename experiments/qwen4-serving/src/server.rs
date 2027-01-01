use crate::{stop::Stops, Prefix, Sampler, Text, Weights};
use anyhow::{ensure, Result};
use axum::{
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::sync::{mpsc, Semaphore};
use tokio_stream::{wrappers::ReceiverStream, StreamExt};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    source: Source,
    shards: [PathBuf; 2],
    tokenizer: PathBuf,
    template: PathBuf,
    context: usize,
    slots: usize,
    thinking: bool,
    int8_kv: bool,
    #[serde(default)]
    metal: bool,
}

#[derive(Deserialize)]
struct Source {
    repository: String,
    revision: String,
    sha256: [String; 2],
}

impl Source {
    fn validate(&self) -> Result<()> {
        let hex = |s: &str, len| s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit());
        ensure!(
            !self.repository.trim().is_empty() && hex(&self.revision, 40),
            "expected a model repository and full revision"
        );
        ensure!(
            self.sha256.iter().all(|s| hex(s, 64)),
            "invalid shard SHA-256"
        );
        Ok(())
    }

    fn verify(&self, paths: [&std::path::Path; 2]) -> Result<()> {
        self.validate()?;
        for (path, expected) in paths.into_iter().zip(&self.sha256) {
            verify_file(path, expected)?;
        }
        Ok(())
    }
}

fn verify_file(path: &std::path::Path, expected: &str) -> Result<()> {
    let mut digest = Sha256::new();
    std::io::copy(&mut fs::File::open(path)?, &mut digest)?;
    ensure!(
        format!("{:x}", digest.finalize()).eq_ignore_ascii_case(expected),
        "wrong Qwen4 asset: {}",
        path.display()
    );
    Ok(())
}

pub fn check_source(paths: Option<[&std::path::Path; 2]>) -> Result<()> {
    #[derive(Deserialize)]
    struct Manifest {
        source: Source,
    }
    let bytes = fs::read(std::env::var("QWEN4_MODEL")?)?;
    let manifest: Manifest = serde_json::from_slice(&bytes)?;
    if let Some(paths) = paths {
        manifest.source.verify(paths)?;
    } else {
        manifest.source.validate()?;
    }
    eprintln!("model.json sha256={:x}", Sha256::digest(&bytes));
    Ok(())
}

struct Engine {
    name: String,
    bearer: String,
    model: Model,
    weights: Weights,
    text: Text,
    available: Arc<Semaphore>,
    idle: Mutex<Vec<Session>>,
}

#[derive(Default)]
struct Session {
    ids: Vec<u32>,
    prefix: Prefix,
    prompt: Option<Box<crate::prefix::Snapshot>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    model: String,
    messages: Vec<Value>,
    #[serde(default)]
    tools: Vec<Value>,
    tool_choice: Option<String>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    #[serde(alias = "max_completion_tokens")]
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    seed: Option<u64>,
    reasoning_effort: Option<String>,
    stop: Option<Value>,
}

#[derive(Deserialize)]
struct StreamOptions {
    include_usage: bool,
}

pub fn serve(path: &str, port: u16, file: &str, name: &str) -> Result<()> {
    let secret = fs::read_to_string(file)?;
    ensure!(
        !secret.trim().is_empty() && !name.is_empty(),
        "missing key or model name"
    );
    let bytes = fs::read(path)?;
    let model: Model = serde_json::from_slice(&bytes)?;
    ensure!(
        model.slots > 0 && model.slots <= 64 && model.context > 0,
        "invalid capacity"
    );
    model.source.verify([&model.shards[0], &model.shards[1]])?;
    verify_file(
        &model.tokenizer,
        "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
    )?;
    verify_file(
        &model.template,
        "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
    )?;
    eprintln!("model.json sha256={:x}", Sha256::digest(&bytes));
    let weights = Weights::open([&model.shards[0], &model.shards[1]])?;
    let weights = if model.metal {
        weights.with_metal(model.context, true)?
    } else {
        weights
    };
    let text = Text::load(&model.tokenizer, &model.template).map_err(anyhow::Error::from_boxed)?;
    let engine = Arc::new(Engine {
        name: name.to_owned(),
        bearer: format!("Bearer {}", secret.trim()),
        available: Arc::new(Semaphore::new(model.slots)),
        idle: Mutex::default(),
        model,
        weights,
        text,
    });
    let router = Router::new()
        .route("/health", get(|| async { Json(json!({"status":"ok"})) }))
        .route("/v1/chat/completions", post(chat))
        .layer(DefaultBodyLimit::max(16 << 20))
        .with_state(engine);
    tokio::runtime::Runtime::new()?.block_on(async {
        let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port)).await?;
        axum::serve(listener, router).await?;
        Ok(())
    })
}

async fn chat(
    State(engine): State<Arc<Engine>>,
    headers: HeaderMap,
    Json(request): Json<Request>,
) -> Result<Response, StatusCode> {
    if headers.get("authorization").map(|v| v.as_bytes()) != Some(engine.bearer.as_bytes()) {
        return Err(StatusCode::UNAUTHORIZED);
    }
    if request.model != engine.name {
        return Err(StatusCode::NOT_FOUND);
    }
    let permit = engine
        .available
        .clone()
        .try_acquire_owned()
        .map_err(|_| StatusCode::TOO_MANY_REQUESTS)?;
    let bad = StatusCode::BAD_REQUEST;
    let thinking = match request.reasoning_effort.as_deref() {
        Some("high") => true,
        Some("none" | "off") => false,
        None => engine.model.thinking,
        _ => return Err(bad),
    };
    let mut sampler = Sampler::new(
        request.temperature.unwrap_or(0.),
        request.top_p.unwrap_or(1.),
        request.seed.unwrap_or_else(rand::random),
    )
    .map_err(|_| bad)?;
    let mut stops = Stops::new(request.stop).map_err(|_| bad)?;
    let tools = match request.tool_choice.as_deref() {
        None | Some("auto") => request.tools,
        Some("none") => Vec::new(),
        _ => return Err(bad),
    };
    if tools.iter().any(|t| {
        t["type"] != "function" || t["function"]["name"].as_str().is_none_or(str::is_empty)
    }) {
        return Err(bad);
    }
    let has_tools = !tools.is_empty();
    let mut parser = crate::tools::Parser::new(&tools);
    let codec = engine.clone();
    let (mut ids, permit) = tokio::task::spawn_blocking(move || {
        let ids = codec
            .text
            .chat_with_tools(&request.messages, thinking, &tools)
            .map_err(|_| StatusCode::BAD_REQUEST)?;
        Ok::<_, StatusCode>((ids, permit))
    })
    .await
    .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)??;
    let prompt = ids.len();
    let remaining = engine.model.context.saturating_sub(prompt);
    let limit = request.max_tokens.unwrap_or(remaining);
    if prompt == 0 || limit == 0 || limit > remaining {
        return Err(bad);
    }
    let stream = request.stream;
    let usage = request.stream_options.is_some_and(|s| s.include_usage);
    let (tx, mut rx) = mpsc::channel::<Value>(8);
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let run = || -> Result<()> {
            let mut session = {
                let mut idle = engine.idle.lock().unwrap();
                let hit = idle
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| {
                        let input = &ids[..prompt - 1];
                        if input.starts_with(&s.ids) {
                            return Some((i, s.ids.len()));
                        }
                        let len = s.prompt.as_ref()?.len;
                        input.starts_with(&s.ids[..len]).then_some((i, len))
                    })
                    .max_by_key(|&(_, len)| len);
                if let Some((i, len)) = hit {
                    let mut session = idle.swap_remove(i);
                    let snapshot = session.prompt.take();
                    if len < session.ids.len() {
                        session.prefix.restore(*snapshot.unwrap());
                        session.ids.truncate(len);
                    }
                    session
                } else {
                    if idle.len() > engine.available.available_permits() {
                        idle.remove(0);
                    }
                    Session {
                        ids: Vec::new(),
                        prompt: None,
                        prefix: if engine.model.int8_kv {
                            Prefix::int8()
                        } else {
                            Prefix::default()
                        },
                    }
                }
            };
            let cached = session.ids.len();
            let mut decoder = engine.text.chat_stream_with_tools(thinking, has_tools);
            let id = format!("chatcmpl-{:016x}", rand::random::<u64>());
            let created = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
            let mut response = json!({"id":id,"created":created,"model":engine.name,"object":"chat.completion.chunk"});
            let mut content = String::new();
            let mut reasoning = String::new();
            let mut calls = Vec::new();
            let mut emit = |delta: Value, finish: Option<&str>| -> Result<()> {
                response["choices"] = json!([{"index":0,"delta":delta,"finish_reason":finish}]);
                tx.blocking_send(response.clone())?;
                Ok(())
            };
            if stream {
                emit(json!({"role":"assistant"}), None)?;
            }
            let mut write = |piece: String, thought: String, output: Vec<Value>| -> Result<()> {
                if stream {
                    if !thought.is_empty() {
                        emit(json!({"reasoning_content":thought}), None)?;
                    }
                    if !piece.is_empty() {
                        emit(json!({"content":piece}), None)?;
                    }
                    if !output.is_empty() {
                        emit(json!({"tool_calls":output}), None)?;
                    }
                } else {
                    content.push_str(&piece);
                    reasoning.push_str(&thought);
                }
                for mut call in output {
                    call.as_object_mut().unwrap().remove("index");
                    calls.push(call);
                }
                Ok(())
            };
            for batch in ids[cached..prompt - 1].chunks(Prefix::BATCH) {
                ensure!(!tx.is_closed(), "cancelled");
                session.prefix.prefill(&engine.weights, batch, || {
                    if tx.is_closed() {
                        return Err(std::io::Error::other("cancelled"));
                    }
                    Ok(())
                })?;
            }
            // Replay the last prompt token to recover logits without retaining the vocabulary.
            session.prompt = Some(Box::new(session.prefix.snapshot(prompt - 1)));
            let mut generated = 0;
            let mut reason = "length";
            for _ in 0..limit {
                ensure!(!tx.is_closed(), "cancelled");
                let logits = session
                    .prefix
                    .logits(&engine.weights, &ids[ids.len() - 1..])?;
                let token = sampler.sample(&logits).map_err(anyhow::Error::msg)?;
                generated += 1;
                let Some(delta) = decoder.push(token).map_err(anyhow::Error::from_boxed)? else {
                    reason = "stop";
                    break;
                };
                let output = parser.push(&delta.content);
                let (piece, stop) = stops.push(&output.content);
                write(piece, delta.reasoning_content, output.tool_calls)?;
                if stop {
                    reason = "stop";
                    break;
                }
                if generated < limit {
                    ids.push(token);
                }
            }
            let tail = decoder.finish().map_err(anyhow::Error::from_boxed)?;
            let mut output = parser.push(&tail.content);
            let last = parser.finish();
            output.content.push_str(&last.content);
            output.tool_calls.extend(last.tool_calls);
            let (mut piece, stop) = stops.push(&output.content);
            if stop {
                reason = "stop";
            }
            piece.push_str(&stops.finish());
            write(piece, tail.reasoning_content, output.tool_calls)?;
            if !calls.is_empty() {
                reason = "tool_calls";
            }
            let counts = json!({"prompt_tokens":prompt,"completion_tokens":generated,"total_tokens":prompt+generated,"prompt_tokens_details":{"cached_tokens":cached}});
            if stream {
                emit(json!({}), Some(reason))?;
                if usage {
                    response["choices"] = json!([]);
                    response["usage"] = counts;
                    tx.blocking_send(response)?;
                }
            } else {
                let mut message = json!({"role":"assistant","content":content});
                if !calls.is_empty() {
                    message["tool_calls"] = Value::Array(calls);
                }
                if !reasoning.is_empty() {
                    message["reasoning_content"] = json!(reasoning);
                }
                response["object"] = json!("chat.completion");
                response["choices"] = json!([{"index":0,"message":message,"finish_reason":reason}]);
                response["usage"] = counts;
                tx.blocking_send(response)?;
            }
            session.ids = ids;
            engine.idle.lock().unwrap().push(session);
            if stream {
                tx.blocking_send(Value::Null)?;
            }
            Ok(())
        };
        if run().is_err() && !tx.is_closed() {
            let _ = tx.blocking_send(json!({"error":{"message":"generation failed"}}));
        }
    });
    if stream {
        let events = ReceiverStream::new(rx).map(|v| {
            let data = if v.is_null() {
                "[DONE]".to_owned()
            } else {
                v.to_string()
            };
            Ok::<_, std::convert::Infallible>(Event::default().data(data))
        });
        Ok(Sse::new(events)
            .keep_alive(KeepAlive::default())
            .into_response())
    } else {
        let value = rx.recv().await.ok_or(StatusCode::INTERNAL_SERVER_ERROR)?;
        if value.get("error").is_some() {
            return Err(StatusCode::INTERNAL_SERVER_ERROR);
        }
        Ok(Json(value).into_response())
    }
}
