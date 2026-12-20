use crate::markdown::StreamRenderer;
use futures::StreamExt;
use npcrs::r#gen::{Message, ToolCall, ToolCallFunction, Usage};
use serde_json::Value;

/// Events surfaced while an SSE stream is being consumed.
///
/// The CLI subscribes to these so each tool call / tool result / content delta
/// is written to the transcript as it arrives. A Ctrl+C, a server crash or a
/// killed process therefore keeps everything up to that instant.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    /// A chunk of assistant text.
    ContentDelta(String),
    /// A tool is about to run.
    ToolStart {
        name: String,
        id: String,
        args: String,
    },
    /// A tool finished and produced its output.
    ToolResult {
        name: String,
        id: String,
        content: String,
    },
    /// A tool failed. Persisted like a result: the provider requires every
    /// `tool_call` to be answered by a `tool` message, so a failure that is
    /// not recorded leaves a dangling call that breaks the next request.
    ToolError {
        name: String,
        id: String,
        error: String,
    },
    /// The stream was cancelled by the user.
    Interrupted,
    /// The agent loop reached its end.
    Finished,
}

pub struct StreamRequest {
    pub model: String,
    pub provider: String,
    pub messages: Vec<Message>,
    pub commandstr: String,
    pub npc: Option<String>,
    pub registered_teams: Option<Vec<String>>,
    pub conversation_id: Option<String>,
    pub current_path: Option<String>,
    pub execution_mode: String,
    /// Client-chosen id used with POST /api/interrupt so the server stops the
    /// agent loop when the user hits Ctrl+C.
    pub stream_id: Option<String>,
}

pub struct StreamResponse {
    pub message: Message,
    pub tool_calls: Vec<ToolCall>,
    pub tool_results: Vec<Message>,
    pub usage: Option<Usage>,
    pub streamed: bool,
    /// True when the user interrupted the stream (Ctrl+C / Esc). Everything
    /// received up to that point is still in message / tool_calls /
    /// tool_results, so callers can finish the turn gracefully instead of
    /// treating it as a failure.
    pub interrupted: bool,
}

pub async fn call_stream(
    client: &reqwest::Client,
    base_url: &str,
    request: &StreamRequest,
    permission_prompt: Option<&(dyn Fn(&str) -> String + Sync)>,
) -> Result<StreamResponse, String> {
    call_stream_with_interrupt(client, base_url, request, permission_prompt, None).await
}

/// Same as `call_stream_with_interrupt` but also forwards incremental events to
/// `sink` as they are parsed off the wire.
pub async fn call_stream_with_sink(
    client: &reqwest::Client,
    base_url: &str,
    request: &StreamRequest,
    permission_prompt: Option<&(dyn Fn(&str) -> String + Sync)>,
    interrupt: Option<tokio::sync::mpsc::UnboundedReceiver<()>>,
    sink: Option<Box<dyn FnMut(StreamEvent) + Send>>,
) -> Result<StreamResponse, String> {
    call_stream_inner(
        client,
        base_url,
        request,
        permission_prompt,
        interrupt,
        sink,
        false,
    )
    .await
}

/// Event-sink only: suppresses terminal rendering and just emits `StreamEvent`s.
pub async fn call_stream_with_sink_no_render(
    client: &reqwest::Client,
    base_url: &str,
    request: &StreamRequest,
    permission_prompt: Option<&(dyn Fn(&str) -> String + Sync)>,
    interrupt: Option<tokio::sync::mpsc::UnboundedReceiver<()>>,
    sink: Option<Box<dyn FnMut(StreamEvent) + Send>>,
) -> Result<StreamResponse, String> {
    call_stream_inner(
        client,
        base_url,
        request,
        permission_prompt,
        interrupt,
        sink,
        true,
    )
    .await
}

pub async fn call_stream_with_interrupt(
    client: &reqwest::Client,
    base_url: &str,
    request: &StreamRequest,
    permission_prompt: Option<&(dyn Fn(&str) -> String + Sync)>,
    interrupt: Option<tokio::sync::mpsc::UnboundedReceiver<()>>,
) -> Result<StreamResponse, String> {
    call_stream_inner(
        client,
        base_url,
        request,
        permission_prompt,
        interrupt,
        None,
        false,
    )
    .await
}

async fn call_stream_inner(
    client: &reqwest::Client,
    base_url: &str,
    request: &StreamRequest,
    permission_prompt: Option<&(dyn Fn(&str) -> String + Sync)>,
    mut interrupt: Option<tokio::sync::mpsc::UnboundedReceiver<()>>,
    mut sink: Option<Box<dyn FnMut(StreamEvent) + Send>>,
    no_render: bool,
) -> Result<StreamResponse, String> {
    let stream_url = format!("{}/api/stream", base_url);
    let body = serde_json::json!({
        "model": request.model,
        "provider": request.provider,
        "messages": request.messages,
        "commandstr": request.commandstr,
        "npc": request.npc,
        "team_dir": request
            .registered_teams
            .as_ref()
            .and_then(|teams| teams.first()),
        "registered_teams": request.registered_teams,
        "conversationId": request.conversation_id,
        "currentPath": request.current_path,
        "executionMode": request.execution_mode,
        "streamId": request.stream_id,
    });

    let resp = client
        .post(&stream_url)
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("HTTP stream request failed: {}", e))?;

    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err(format!("HTTP stream returned {}: {}", status, text));
    }

    let mut content = String::new();
    let mut reasoning = String::new();
    let mut thinking = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    let mut tool_results: Vec<Message> = Vec::new();
    let mut usage: Option<Usage> = None;
    let mut saw_output = false;
    let mut thinking_started = false;
    let mut reasoning_started = false;
    let mut renderer = if no_render {
        StreamRenderer::silent()
    } else {
        StreamRenderer::new()
    };

    let mut stream = resp.bytes_stream();
    let mut pending = String::new();
    let mut interrupted_by_user = false;

    loop {
        let chunk = if let Some(ref mut rx) = interrupt {
            tokio::select! {
                biased;
                _ = rx.recv() => {
                    interrupted_by_user = true;
                    break;
                }
                chunk = stream.next() => chunk,
            }
        } else {
            stream.next().await
        };
        let chunk = match chunk {
            Some(Ok(bytes)) => bytes,
            Some(Err(e)) => return Err(format!("HTTP stream chunk: {}", e)),
            None => break,
        };
        let chunk_text = String::from_utf8_lossy(&chunk);
        pending.push_str(&chunk_text);

        while let Some(sep_pos) = pending.find("\n\n").or_else(|| pending.find("\r\n\r\n")) {
            let event_text = pending[..sep_pos].to_string();
            let newline_len = if pending[sep_pos..].starts_with("\r\n\r\n") {
                4
            } else {
                2
            };
            pending.replace_range(..sep_pos + newline_len, "");

            let data = match parse_sse_event_data(&event_text) {
                Some(d) => d,
                None => continue,
            };
            if data.trim() == "[DONE]" {
                break;
            }

            let json: Value = match serde_json::from_str(&data) {
                Ok(v) => v,
                Err(_) => continue,
            };

            let pause = apply_sse_event(
                client,
                base_url,
                json,
                &mut content,
                &mut reasoning,
                &mut thinking,
                &mut thinking_started,
                &mut reasoning_started,
                &mut tool_calls,
                &mut tool_results,
                &mut usage,
                &mut saw_output,
                &mut renderer,
                permission_prompt,
                sink.as_mut()
                    .map(|b| &mut **b as &mut dyn FnMut(StreamEvent)),
                no_render,
            );
            if pause {
                continue;
            }
        }
    }

    if !pending.trim().is_empty() {
        if let Some(data) = parse_sse_event_data(&pending) {
            if data.trim() != "[DONE]" {
                if let Ok(json) = serde_json::from_str(&data) {
                    let _ = apply_sse_event(
                        client,
                        base_url,
                        json,
                        &mut content,
                        &mut reasoning,
                        &mut thinking,
                        &mut thinking_started,
                        &mut reasoning_started,
                        &mut tool_calls,
                        &mut tool_results,
                        &mut usage,
                        &mut saw_output,
                        &mut renderer,
                        permission_prompt,
                        sink.as_mut()
                            .map(|b| &mut **b as &mut dyn FnMut(StreamEvent)),
                        no_render,
                    );
                }
            }
        }
    }

    // If we left the loop because the user interrupted, tell the server to stop
    // the agent loop too. Without this the Python process keeps running tool
    // calls for minutes after the CLI has returned to the prompt.
    if interrupted_by_user {
        if let Some(stream_id) = request.stream_id.as_deref() {
            let url = format!("{}/api/interrupt", base_url);
            let body = serde_json::json!({ "streamId": stream_id });
            let c = client.clone();
            let _ = c.post(&url).json(&body).send().await;
        }
        if let Some(cb) = sink.as_mut() {
            cb(StreamEvent::Interrupted);
        }
    } else if let Some(cb) = sink.as_mut() {
        cb(StreamEvent::Finished);
    }

    if !no_render {
        renderer.flush();
    }

    if !content.is_empty() {
        let dedented: String = content
            .lines()
            .map(|line| line.trim_start())
            .collect::<Vec<_>>()
            .join("\n");
        content = dedented;
    }

    tool_calls.retain(|tc| !tc.function.name.is_empty());

    let message = Message {
        role: "assistant".to_string(),
        content: if content.is_empty() {
            None
        } else {
            Some(content)
        },
        tool_calls: if tool_calls.is_empty() {
            None
        } else {
            Some(tool_calls.clone())
        },
        tool_call_id: None,
        name: None,
        thinking: if thinking.is_empty() {
            None
        } else {
            Some(thinking)
        },
        reasoning_content: if reasoning.is_empty() {
            None
        } else {
            Some(reasoning)
        },
    };

    Ok(StreamResponse {
        message,
        tool_calls,
        tool_results,
        usage,
        streamed: saw_output,
        interrupted: interrupted_by_user,
    })
}

fn parse_sse_event_data(event_text: &str) -> Option<String> {
    let mut data_lines: Vec<&str> = Vec::new();
    for line in event_text.lines() {
        let line = line.trim_start();
        if line.is_empty() || line.starts_with(':') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            data_lines.push(rest.strip_prefix(' ').unwrap_or(rest));
        }
    }
    if data_lines.is_empty() {
        None
    } else {
        Some(data_lines.join("\n"))
    }
}

fn apply_sse_event(
    client: &reqwest::Client,
    base_url: &str,
    json: Value,
    content: &mut String,
    reasoning: &mut String,
    thinking: &mut String,
    thinking_started: &mut bool,
    reasoning_started: &mut bool,
    tool_calls: &mut Vec<ToolCall>,
    tool_results: &mut Vec<Message>,
    usage: &mut Option<Usage>,
    saw_output: &mut bool,
    renderer: &mut StreamRenderer,
    permission_prompt: Option<&(dyn Fn(&str) -> String + Sync)>,
    mut sink: Option<&mut (dyn FnMut(StreamEvent) + '_)>,
    no_render: bool,
) -> bool {
    if let Some(typ) = json.get("type").and_then(|v| v.as_str()) {
        match typ {
            "usage" => {
                *usage = Some(Usage {
                    prompt_tokens: json
                        .get("input_tokens")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0),
                    completion_tokens: json
                        .get("output_tokens")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0),
                    total_tokens: json
                        .get("total_tokens")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0),
                    cost_usd: json.get("cost").and_then(|v| v.as_f64()).unwrap_or(0.0),
                });
            }
            "message_stop" | "stop" => {}
            "error" => {
                if let Some(msg) = json.get("message").and_then(|v| v.as_str()) {
                    if !no_render {
                        eprintln!("\x1b[31mstream error: {}\x1b[0m", msg);
                    }
                }
            }
            "tool_call" | "tool_execution_start" => {
                if let Some(tc) = json.get("tool_call").or_else(|| json.get("tool_calls")) {
                    append_tool_call_json(tc, tool_calls, saw_output);
                }
            }
            "tool_start" => {
                let name = json.get("name").and_then(|v| v.as_str()).unwrap_or("tool");
                let tool_id = json
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let args = json
                    .get("args")
                    .map(|v| {
                        if let Some(s) = v.as_str() {
                            s.to_string()
                        } else {
                            v.to_string()
                        }
                    })
                    .unwrap_or_default();
                if let Some(cb) = sink.as_mut() {
                    cb(StreamEvent::ToolStart {
                        name: name.to_string(),
                        id: tool_id.clone(),
                        args,
                    });
                }
                if !no_render {
                    renderer.flush();
                    eprint!("\r\n\x1b[90m┌─ ⚡ {}\x1b[0m\r\n", name);
                    let _ = std::io::Write::flush(&mut std::io::stderr());
                    renderer.clear();
                }
                *saw_output = true;
            }
            "tool_result" => {
                let name = json.get("name").and_then(|v| v.as_str()).unwrap_or("tool");
                let tool_id = json
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let result_text = json
                    .get("result")
                    .map(|v| {
                        if let Some(s) = v.as_str() {
                            s.to_string()
                        } else {
                            serde_json::to_string_pretty(v).unwrap_or_else(|_| v.to_string())
                        }
                    })
                    .unwrap_or_default();
                let content_text = json.get("content").and_then(|v| v.as_str()).unwrap_or("");
                let display = if !result_text.is_empty() {
                    result_text
                } else if !content_text.is_empty() {
                    content_text.to_string()
                } else {
                    String::new()
                };
                if !no_render {
                    renderer.flush();
                    let max_lines = std::env::var("NPCSH_TOOL_LINES")
                        .ok()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(24);
                    let max_chars = std::env::var("NPCSH_TOOL_CHARS")
                        .ok()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(1200);
                    let trimmed = display.trim_end_matches(['\n', '\r']).to_string();
                    let mut preview = trimmed.clone();
                    let mut truncated = false;
                    if preview.chars().count() > max_chars {
                        preview = preview.chars().take(max_chars).collect::<String>();
                        truncated = true;
                    }
                    let lines: Vec<String> = preview
                        .lines()
                        .map(|l| {
                            if l.chars().count() > 120 {
                                format!("{}…", l.chars().take(119).collect::<String>())
                            } else {
                                l.to_string()
                            }
                        })
                        .collect();
                    let visible_lines = lines.len().min(max_lines);
                    for (i, line) in lines.iter().take(visible_lines).enumerate() {
                        let prefix = if i == 0 {
                            format!("\x1b[90m│\x1b[0m  ")
                        } else {
                            "\x1b[90m│\x1b[0m  ".to_string()
                        };
                        eprint!("{}{}\r\n", prefix, line);
                        let _ = std::io::Write::flush(&mut std::io::stderr());
                    }
                    if lines.len() > max_lines || truncated {
                        let total = trimmed.lines().count();
                        let extra = total.saturating_sub(max_lines);
                        let suffix = if truncated {
                            format!(" | {}+ chars", trimmed.chars().count() - max_chars)
                        } else {
                            String::new()
                        };
                        eprint!(
                            "\r\n\x1b[90m│  … {} more line{}{}\x1b[0m\r\n",
                            extra,
                            if extra == 1 { "" } else { "s" },
                            suffix
                        );
                        let _ = std::io::Write::flush(&mut std::io::stderr());
                    }
                    eprint!("\x1b[90m└─ \x1b[36m{} result\x1b[0m\r\n", name);
                    eprint!("\r\n");
                    let _ = std::io::Write::flush(&mut std::io::stderr());
                    renderer.clear();
                }
                *saw_output = true;
                if let Some(cb) = sink.as_mut() {
                    cb(StreamEvent::ToolResult {
                        name: name.to_string(),
                        id: tool_id.clone(),
                        content: display.clone(),
                    });
                }
                if !display.is_empty() {
                    tool_results.push(Message {
                        role: "tool".to_string(),
                        content: Some(display),
                        tool_calls: None,
                        tool_call_id: if tool_id.is_empty() {
                            None
                        } else {
                            Some(tool_id)
                        },
                        name: Some(name.to_string()),
                        thinking: None,
                        reasoning_content: None,
                    });
                }
            }
            "permission_request" => {
                let request_id = json
                    .get("request_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let command_key = json
                    .get("command_key")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let args_preview = json
                    .get("args_preview")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let tool_name = json
                    .get("tool_name")
                    .and_then(|v| v.as_str())
                    .unwrap_or(command_key);
                let decision = permission_prompt
                    .map(|f| {
                        f(format!(
                            "Permission Required: {}\nCommand: {}\nArgs: {}",
                            tool_name, command_key, args_preview
                        )
                        .as_str())
                    })
                    .unwrap_or_else(|| "No".to_string());
                let resp_url = format!("{}/api/permission_response", base_url);
                let body = serde_json::json!({
                    "request_id": request_id,
                    "decision": decision,
                });
                let post_client = client.clone();
                tokio::spawn(async move {
                    let _ = post_client.post(&resp_url).json(&body).send().await;
                });
                if !no_render {
                    renderer.flush();
                    eprint!("\r\n");
                    renderer.clear();
                }
                *saw_output = true;
                return true;
            }
            "tool_error" => {
                let name = json.get("name").and_then(|v| v.as_str()).unwrap_or("tool");
                let err = json
                    .get("error")
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown error");
                let tool_id = json
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if let Some(cb) = sink.as_mut() {
                    cb(StreamEvent::ToolError {
                        name: name.to_string(),
                        id: tool_id.clone(),
                        error: err.to_string(),
                    });
                }
                if !no_render {
                    renderer.flush();
                    eprint!("\r\n\x1b[31m┌─ {} error\x1b[0m\r\n", name);
                    for line in err.lines() {
                        eprint!("\x1b[31m│  {}\x1b[0m\r\n", line);
                        let _ = std::io::Write::flush(&mut std::io::stderr());
                    }
                    eprint!("\x1b[31m└─\x1b[0m\r\n");
                    let _ = std::io::Write::flush(&mut std::io::stderr());
                    renderer.clear();
                }
                *saw_output = true;
            }
            _ => {}
        }
        return false;
    }

    if let Some(choices) = json.get("choices").and_then(|v| v.as_array()) {
        for choice in choices {
            if let Some(delta) = choice.get("delta") {
                if let Some(text) = delta.get("content").and_then(|v| v.as_str()) {
                    let new_text =
                        if content.len() > text.len() || !text.starts_with(content.as_str()) {
                            text
                        } else {
                            &text[content.len()..]
                        };
                    if !new_text.is_empty() {
                        content.push_str(new_text);
                        *saw_output = true;
                        if let Some(cb) = sink.as_mut() {
                            cb(StreamEvent::ContentDelta(new_text.to_string()));
                        }
                        renderer.push(new_text);
                        if !no_render {
                            let _ = std::io::Write::flush(&mut std::io::stderr());
                        }
                    }
                }
                if let Some(t) = delta.get("thinking").and_then(|v| v.as_str()) {
                    thinking.push_str(t);
                    *saw_output = true;
                    if !no_render {
                        if !*thinking_started {
                            *thinking_started = true;
                            eprint!("\r\n\x1b[90m{}\x1b[0m", t);
                        } else {
                            eprint!("\x1b[90m{}\x1b[0m", t);
                        }
                        let _ = std::io::Write::flush(&mut std::io::stderr());
                    }
                }
                if let Some(r) = delta.get("reasoning_content").and_then(|v| v.as_str()) {
                    reasoning.push_str(r);
                    *saw_output = true;
                    if !no_render {
                        if !*reasoning_started {
                            *reasoning_started = true;
                            eprint!("\r\n\x1b[90m{}\x1b[0m", r);
                        } else {
                            eprint!("\x1b[90m{}\x1b[0m", r);
                        }
                        let _ = std::io::Write::flush(&mut std::io::stderr());
                    }
                }
                if let Some(deltas) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                    for (i, d) in deltas.iter().enumerate() {
                        let idx = d
                            .get("index")
                            .and_then(|v| v.as_u64())
                            .map(|n| n as usize)
                            .unwrap_or(i);
                        while tool_calls.len() <= idx {
                            tool_calls.push(ToolCall {
                                id: String::new(),
                                r#type: "function".to_string(),
                                function: ToolCallFunction {
                                    name: String::new(),
                                    arguments: String::new(),
                                },
                            });
                        }
                        *saw_output = true;
                        if let Some(id) = d.get("id").and_then(|v| v.as_str()) {
                            if !id.is_empty() {
                                tool_calls[idx].id = id.to_string();
                            }
                        }
                        if let Some(tc_type) = d.get("type").and_then(|v| v.as_str()) {
                            if !tc_type.is_empty() {
                                tool_calls[idx].r#type = tc_type.to_string();
                            }
                        }
                        if let Some(func) = d.get("function") {
                            if let Some(name) = func.get("name").and_then(|v| v.as_str()) {
                                if !name.is_empty() {
                                    tool_calls[idx].function.name = name.to_string();
                                }
                            }
                            if let Some(args) = func.get("arguments").and_then(|v| v.as_str()) {
                                tool_calls[idx].function.arguments.push_str(args);
                            }
                        }
                    }
                }
            }
            if let Some(finish) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                if finish == "stop" || finish == "length" {}
            }
        }
    }
    false
}

fn append_tool_call_json(tc: &Value, tool_calls: &mut Vec<ToolCall>, saw_output: &mut bool) {
    if let Some(arr) = tc.as_array() {
        for item in arr {
            append_tool_call_json(item, tool_calls, saw_output);
        }
        return;
    }
    let id = tc
        .get("id")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let name = tc
        .get("name")
        .or_else(|| tc.get("function_name"))
        .or_else(|| tc.get("function").and_then(|f| f.get("name")))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let args = tc
        .get("arguments")
        .or_else(|| tc.get("function").and_then(|f| f.get("arguments")))
        .and_then(|v| {
            if let Some(s) = v.as_str() {
                Some(s.to_string())
            } else {
                serde_json::to_string(v).ok()
            }
        })
        .unwrap_or_default();
    if !name.is_empty() {
        tool_calls.push(ToolCall {
            id,
            r#type: "function".to_string(),
            function: ToolCallFunction {
                name,
                arguments: args,
            },
        });
        *saw_output = true;
    }
}
