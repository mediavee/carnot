//! JSON-RPC 2.0 messages and newline-delimited stdout framing shared by the stdio hosts
//! (`rpc`, `acp`, `host_ext`).

pub(crate) use carnot_core::jsonrpc::{rpc_err, rpc_notify, rpc_ok, rpc_request};

use serde_json::Value;
use std::sync::Arc;
use tokio::io::AsyncWriteExt;
use tokio::sync::Mutex;

/// The process stdout, shared by every task that writes frames to the host.
pub(crate) type SharedStdout = Arc<Mutex<tokio::io::Stdout>>;

/// Writes `frame` as one line and flushes it, holding the lock so concurrent frames never
/// interleave.
pub(crate) async fn write_frame(stdout: &SharedStdout, frame: &Value) -> std::io::Result<()> {
    let mut line = serde_json::to_string(frame).unwrap_or_else(|_| "{}".into());
    line.push('\n');
    let mut out = stdout.lock().await;
    out.write_all(line.as_bytes()).await?;
    out.flush().await
}
