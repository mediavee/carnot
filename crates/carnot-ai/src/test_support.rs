use crate::{ProviderRequest, StreamEvent};
use carnot_core::{CacheTtl, Message, NativeWebConfig, ReasoningEffort, StopReason, Usage};
use serde_json::Value;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;

pub(crate) async fn read_http_request(stream: &mut TcpStream) -> (String, String, String) {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let mut header_end = None;
    let mut content_len = 0usize;
    while let Ok(n) = stream.read(&mut tmp).await {
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if header_end.is_none()
            && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
        {
            header_end = Some(pos + 4);
            let hdr_str = String::from_utf8_lossy(&buf[..pos]);
            for line in hdr_str.lines() {
                if let Some((k, v)) = line.split_once(':')
                    && k.eq_ignore_ascii_case("content-length")
                {
                    content_len = v.trim().parse().unwrap_or(0);
                }
            }
        }
        if let Some(he) = header_end
            && buf.len() >= he + content_len
        {
            break;
        }
    }
    let he = header_end.unwrap_or(buf.len());
    let headers = String::from_utf8_lossy(&buf[..he]).into_owned();
    let first_line = headers.lines().next().unwrap_or("").to_owned();
    let body = String::from_utf8_lossy(&buf[he..]).into_owned();
    (first_line, headers, body)
}

type MockHttpResponse = (u16, Vec<(&'static str, &'static str)>, String);
pub(crate) type CapturedRequests = Arc<Mutex<Vec<(String, String, String)>>>;

/// Spins up a tiny real HTTP/1.1 mock server on 127.0.0.1 that captures incoming requests
/// and returns scripted `(status, extra_headers, body)` responses in order.
pub(crate) async fn spawn_mock_http(
    responses: Vec<MockHttpResponse>,
) -> (String, CapturedRequests) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let captured: CapturedRequests = Arc::new(Mutex::new(Vec::new()));
    let cap_clone = Arc::clone(&captured);

    tokio::spawn(async move {
        let mut queue = std::collections::VecDeque::from(responses);
        while let Ok((mut stream, _)) = listener.accept().await {
            let req = read_http_request(&mut stream).await;
            if let Ok(mut g) = cap_clone.lock() {
                g.push(req);
            }
            let (status, extra_hdrs, resp_body) =
                queue.pop_front().unwrap_or((200, vec![], String::new()));
            let reason = match status {
                200 => "OK",
                401 => "Unauthorized",
                404 => "Not Found",
                429 => "Too Many Requests",
                _ => "Error",
            };
            let mut raw = format!(
                "HTTP/1.1 {status} {reason}\r\nContent-Length: {}\r\nConnection: close\r\n",
                resp_body.len()
            );
            for (k, v) in extra_hdrs {
                let _ = write!(raw, "{k}: {v}\r\n");
            }
            raw.push_str("\r\n");
            raw.push_str(&resp_body);
            let _ = stream.write_all(raw.as_bytes()).await;
            let _ = stream.shutdown().await;
            if queue.is_empty() {
                break;
            }
        }
    });

    (format!("http://{addr}"), captured)
}

pub(crate) async fn mock_sse(frame: &str) -> String {
    spawn_mock_http(vec![(
        200,
        vec![("Content-Type", "text/event-stream")],
        frame.into(),
    )])
    .await
    .0
}

pub(crate) fn captured_json(requests: &[(String, String, String)], index: usize) -> Value {
    serde_json::from_str(&requests[index].2).expect("JSON request body")
}

pub(crate) fn stream_request(model: &str, prefix_hash: &str) -> ProviderRequest {
    ProviderRequest {
        model: model.into(),
        static_system_prompt: "SYS".into(),
        tools: vec![],
        prefix_hash: prefix_hash.into(),
        session_id: "s".into(),
        messages: vec![Arc::new(Message::user_text("hi"))],
        checkpoint_index: None,
        max_output_tokens: 1024,
        effort: ReasoningEffort::Medium,
        cache_ttl: CacheTtl::Short,
        skip_tail_cache_write: false,
        disable_tool_use: false,
        native_web: NativeWebConfig::default(),
        ephemeral_tail_notes: vec![],
        diagnosis_session_id: None,
        sticky_turn_id: None,
    }
}

pub(crate) struct CollectedStream {
    pub(crate) text: String,
    pub(crate) thinking: String,
    pub(crate) message: Message,
    pub(crate) usage: Usage,
    pub(crate) stop_reason: StopReason,
}

pub(crate) async fn collect_stream(mut rx: mpsc::Receiver<StreamEvent>) -> CollectedStream {
    let mut text = String::new();
    let mut thinking = String::new();
    let mut done = None;
    while let Some(event) = rx.recv().await {
        match event {
            StreamEvent::TextDelta(delta) => text.push_str(&delta),
            StreamEvent::ThinkingDelta(delta) => thinking.push_str(&delta),
            StreamEvent::Done {
                message,
                usage,
                stop_reason,
                ..
            } => done = Some((message, usage, stop_reason)),
            StreamEvent::Error { message, .. } | StreamEvent::ContextOverflow(message) => {
                panic!("unexpected stream failure: {message}")
            }
            StreamEvent::ToolCallReady { .. } => {}
        }
    }
    let (message, usage, stop_reason) = done.expect("Done event");
    CollectedStream {
        text,
        thinking,
        message,
        usage,
        stop_reason,
    }
}
