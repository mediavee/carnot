//! Streaming plumbing shared by the HTTP + SSE provider adapters: the read loop with its
//! cancellation, idle-timeout and read-error handling, the HTTP error mapper and the terminal
//! events. Each adapter keeps only its own wire format in an [`SseSink`].

use crate::StreamEvent;
use crate::compat::{is_context_overflow, is_retryable_status, parse_retry_after_ms};
use carnot_core::sse::{SseDecoder, field_value};
use carnot_core::{
    CarnotError, ContentBlock, Message, ModelPricing, RateLimitWindow, Role, StopReason, Usage,
};
use futures_util::StreamExt;
use std::future::Future;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

pub(crate) const STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(300);
pub(crate) const HTTP_HEADERS_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_SSE_EVENT_BYTES: usize = 16 * 1024 * 1024;

/// Turns a non-success HTTP response into the error `Provider::stream` returns.
pub(crate) async fn http_error(provider_id: &str, resp: reqwest::Response) -> CarnotError {
    let status = resp.status();
    let retry_after_ms = parse_retry_after_ms(resp.headers());
    let text = resp.text().await.unwrap_or_default();
    if is_context_overflow(Some(status.as_u16()), &text) {
        return CarnotError::ContextOverflow(text);
    }
    CarnotError::Provider {
        provider: provider_id.to_owned(),
        message: format!("HTTP {status}: {text}"),
        retryable: is_retryable_status(status.as_u16()),
        retry_after_ms,
    }
}

pub(crate) async fn send_error(
    tx: &mpsc::Sender<StreamEvent>,
    message: impl Into<String>,
    retryable: bool,
) {
    let message = message.into();
    let _ = tx.send(StreamEvent::Error { message, retryable }).await;
}

/// Reports an error the provider sent in-stream, as a context overflow when it reads like one.
pub(crate) async fn send_provider_error(
    tx: &mpsc::Sender<StreamEvent>,
    message: String,
    retryable: bool,
) {
    let event = if is_context_overflow(None, &message) {
        StreamEvent::ContextOverflow(message)
    } else {
        StreamEvent::Error { message, retryable }
    };
    let _ = tx.send(event).await;
}

/// Prices `usage` and builds the final assistant `StreamEvent::Done`.
pub(crate) fn build_done_event(
    content: Vec<ContentBlock>,
    mut usage: Usage,
    pricing: ModelPricing,
    stop_reason: StopReason,
    rate_limits: Vec<RateLimitWindow>,
) -> StreamEvent {
    usage.compute_cost(pricing);
    let message = Message {
        role: Role::Assistant,
        provenance: carnot_core::PromptProvenance::Directive,
        content,
    };
    StreamEvent::Done {
        message,
        usage,
        stop_reason,
        rate_limits,
    }
}

/// Prices `usage` and sends the final assistant message.
pub(crate) async fn send_done(
    tx: &mpsc::Sender<StreamEvent>,
    content: Vec<ContentBlock>,
    usage: Usage,
    pricing: ModelPricing,
    stop_reason: StopReason,
    rate_limits: Vec<RateLimitWindow>,
) {
    let _ = tx
        .send(build_done_event(
            content,
            usage,
            pricing,
            stop_reason,
            rate_limits,
        ))
        .await;
}

/// What an adapter does with the payload unit the loop hands it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SseUnit {
    /// One call per event, its `data` lines joined (the SSE specification).
    Event,
    /// One call per `data:` line, for servers that do not separate events with a blank line.
    Line,
}

/// What the read loop does after a payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Flow {
    Continue,
    /// The stream's end sentinel arrived: stop reading.
    Stop,
    /// The sink already sent a terminal event.
    Abort,
    /// Cancellation fired; unwind immediately without blocking on channel backpressure.
    Cancelled,
}

/// Terminal outcome of [`drive_sse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SseOutcome {
    /// Stream reached EOF or `Flow::Stop` cleanly; caller may emit `Done`.
    Finished,
    /// Stream already sent a terminal error (timeout, read error, or sink `Flow::Abort`).
    Aborted,
    /// Cancellation fired; the HTTP response has already been dropped without awaiting `tx`
    /// backpressure so callers can clean up state (e.g. sticky headers) before sending `"cancelled"`.
    Cancelled,
}

/// The wire format of one adapter: consumes `data` payloads, emits deltas on `tx`.
pub(crate) trait SseSink: Send {
    fn on_data<'a>(
        &'a mut self,
        data: &'a str,
        tx: &'a mpsc::Sender<StreamEvent>,
    ) -> impl Future<Output = Flow> + Send + 'a;
}

/// Reads `resp` to its end, feeding every payload to `sink`.
pub(crate) async fn drive_sse<S: SseSink>(
    resp: reqwest::Response,
    cancel: &CancellationToken,
    tx: &mpsc::Sender<StreamEvent>,
    unit: SseUnit,
    sink: &mut S,
) -> SseOutcome {
    let mut stream = resp.bytes_stream();
    let mut decoder = SseDecoder::new();
    loop {
        if cancel.is_cancelled() {
            return SseOutcome::Cancelled;
        }
        let next_chunk = tokio::select! {
            biased;
            () = cancel.cancelled() => return SseOutcome::Cancelled,
            res = tokio::time::timeout(STREAM_IDLE_TIMEOUT, stream.next()) => res,
        };
        let Ok(chunk) = next_chunk else {
            send_error(tx, "stream idle timeout (300s)", true).await;
            return SseOutcome::Aborted;
        };
        let eof = match chunk {
            Some(Ok(bytes)) => {
                if decoder.pending_len().saturating_add(bytes.len()) > MAX_SSE_EVENT_BYTES {
                    send_error(tx, "SSE stream buffer exceeded 16 MiB limit", true).await;
                    return SseOutcome::Aborted;
                }
                decoder.push(&bytes);
                false
            }
            Some(Err(_)) => {
                send_error(tx, "stream read error", true).await;
                return SseOutcome::Aborted;
            }
            None => true,
        };
        let flow = match unit {
            SseUnit::Event => feed_events(&mut decoder, eof, cancel, tx, sink).await,
            SseUnit::Line => feed_lines(&mut decoder, eof, cancel, tx, sink).await,
        };
        match flow {
            Flow::Abort => return SseOutcome::Aborted,
            Flow::Cancelled => return SseOutcome::Cancelled,
            Flow::Stop | Flow::Continue if cancel.is_cancelled() => return SseOutcome::Cancelled,
            Flow::Stop => return SseOutcome::Finished,
            Flow::Continue if eof => return SseOutcome::Finished,
            Flow::Continue => {}
        }
    }
}

async fn feed_events<S: SseSink>(
    decoder: &mut SseDecoder,
    eof: bool,
    cancel: &CancellationToken,
    tx: &mpsc::Sender<StreamEvent>,
    sink: &mut S,
) -> Flow {
    while let Some(event) = decoder.next_event() {
        if let Some(data) = event.data() {
            let flow = tokio::select! {
                biased;
                () = cancel.cancelled() => return Flow::Cancelled,
                f = sink.on_data(&data, tx) => f,
            };
            if flow != Flow::Continue {
                return flow;
            }
        }
    }
    // A final event the server did not terminate with a blank line still counts.
    if eof
        && let Some(event) = decoder.finish()
        && let Some(data) = event.data()
    {
        return tokio::select! {
            biased;
            () = cancel.cancelled() => Flow::Cancelled,
            f = sink.on_data(&data, tx) => f,
        };
    }
    Flow::Continue
}

async fn feed_lines<S: SseSink>(
    decoder: &mut SseDecoder,
    eof: bool,
    cancel: &CancellationToken,
    tx: &mpsc::Sender<StreamEvent>,
    sink: &mut S,
) -> Flow {
    while let Some(line) = decoder.next_line() {
        if let Some(data) = field_value(line.trim(), "data") {
            let flow = tokio::select! {
                biased;
                () = cancel.cancelled() => return Flow::Cancelled,
                f = sink.on_data(data.trim(), tx) => f,
            };
            if flow != Flow::Continue {
                return flow;
            }
        }
    }
    if eof
        && let Some(tail) = decoder.finish()
        && let Some(data) = field_value(tail.raw().trim(), "data")
    {
        return tokio::select! {
            biased;
            () = cancel.cancelled() => Flow::Cancelled,
            f = sink.on_data(data.trim(), tx) => f,
        };
    }
    Flow::Continue
}
