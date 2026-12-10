//! JSON-RPC 2.0 message builders and, behind the `rt` feature, a multiplexed peer over a byte
//! stream.

use serde_json::{Value, json};

/// Builds a message from already-owned fields, so large `params` are moved, not re-serialized.
fn message<const N: usize>(fields: [(&str, Value); N]) -> Value {
    let mut map = serde_json::Map::with_capacity(N + 1);
    map.insert("jsonrpc".into(), Value::from("2.0"));
    for (key, value) in fields {
        map.insert(key.into(), value);
    }
    Value::Object(map)
}

/// A request: `{"jsonrpc":"2.0","id":…,"method":…,"params":…}`.
pub fn rpc_request(id: impl Into<Value>, method: &str, params: Value) -> Value {
    message([
        ("id", id.into()),
        ("method", method.into()),
        ("params", params),
    ])
}

/// A notification: a request without an `id`, which expects no reply.
pub fn rpc_notify(method: &str, params: Value) -> Value {
    message([("method", method.into()), ("params", params)])
}

/// A successful response to request `id`.
pub fn rpc_ok(id: impl Into<Value>, result: Value) -> Value {
    message([("id", id.into()), ("result", result)])
}

/// An error response to request `id`.
pub fn rpc_err(
    id: impl Into<Value>,
    code: impl Into<i64>,
    message_text: impl Into<String>,
) -> Value {
    message([
        ("id", id.into()),
        (
            "error",
            json!({ "code": code.into(), "message": message_text.into() }),
        ),
    ])
}

#[cfg(feature = "rt")]
pub use peer::{DEFAULT_MAX_MESSAGE_BYTES, Framing, JsonRpcPeer, PeerError, PeerHandler};

#[cfg(feature = "rt")]
mod peer {
    use super::{rpc_err, rpc_notify, rpc_ok, rpc_request};
    use serde_json::Value;
    use std::collections::HashMap;
    use std::future::Future;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
    use std::time::Duration;
    use tokio::io::{
        AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader,
    };
    use tokio::sync::{Notify, mpsc, oneshot};

    /// Largest message a peer reads before it treats the stream as broken.
    pub const DEFAULT_MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

    const WRITE_QUEUE: usize = 256;
    const REPLY_QUEUE: usize = 64;

    /// How messages are delimited on the wire.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Framing {
        /// One JSON document per `\n`-terminated line (MCP stdio, `carnot-ext/1`).
        Lines,
        /// `Content-Length: N\r\n\r\n` followed by `N` bytes (LSP base protocol).
        ContentLength,
    }

    /// Why a request produced no result.
    #[derive(Debug)]
    pub enum PeerError {
        /// The remote side answered with this JSON-RPC `error` object.
        Rpc(Value),
        Cancelled,
        Timeout,
        /// The writer is gone, so the message never left.
        WriteClosed,
        /// The stream ended, failed or sent an oversized message before the reply arrived.
        ReadClosed,
    }

    /// Reacts to what the remote side initiates. Both methods run on the reader task and must
    /// not block.
    pub trait PeerHandler: Send + Sync + 'static {
        /// Answers a request; `Err((code, message))` is sent back as a JSON-RPC error.
        fn on_request(&self, method: &str, _params: &Value) -> Result<Value, (i64, String)> {
            Err((-32601, format!("method not found: {method}")))
        }

        fn on_notification(&self, _method: &str, _params: &Value) {}
    }

    /// A peer that accepts nothing: requests get `-32601`, notifications are dropped.
    impl PeerHandler for () {}

    type Reply = Result<Value, PeerError>;
    type Pending = Arc<Mutex<HashMap<u64, oneshot::Sender<Reply>>>>;

    fn lock(pending: &Pending) -> MutexGuard<'_, HashMap<u64, oneshot::Sender<Reply>>> {
        pending.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn encode(framing: Framing, message: &Value) -> Vec<u8> {
        let mut body = serde_json::to_vec(message).unwrap_or_default();
        match framing {
            Framing::Lines => {
                body.push(b'\n');
                body
            }
            Framing::ContentLength => {
                let mut out = format!("Content-Length: {}\r\n\r\n", body.len()).into_bytes();
                out.append(&mut body);
                out
            }
        }
    }

    /// Reads one `\n`-terminated line into `buf`; `Err(())` at end of stream or past the limit.
    async fn read_line<R: AsyncRead + Unpin>(
        reader: &mut BufReader<R>,
        max_bytes: usize,
        buf: &mut Vec<u8>,
    ) -> Result<(), ()> {
        buf.clear();
        let n = reader
            .take((max_bytes as u64).saturating_add(1))
            .read_until(b'\n', buf)
            .await
            .unwrap_or_default();
        if n == 0 || buf.len() > max_bytes {
            Err(())
        } else {
            Ok(())
        }
    }

    /// Reads one message, `Ok(None)` for a frame to skip, `Err(())` when the stream is done.
    async fn read_message<R: AsyncRead + Unpin>(
        reader: &mut BufReader<R>,
        framing: Framing,
        max_bytes: usize,
        buf: &mut Vec<u8>,
    ) -> Result<Option<Value>, ()> {
        match framing {
            Framing::Lines => read_line(reader, max_bytes, buf).await?,
            Framing::ContentLength => {
                let mut content_len: Option<usize> = None;
                loop {
                    read_line(reader, max_bytes, buf).await?;
                    let header = String::from_utf8_lossy(buf);
                    let header = header.trim();
                    if header.is_empty() {
                        break;
                    }
                    if let Some((key, value)) = header.split_once(':')
                        && key.eq_ignore_ascii_case("content-length")
                    {
                        content_len = value.trim().parse().ok();
                    }
                }
                let Some(len) = content_len else {
                    return Ok(None);
                };
                if len > max_bytes {
                    return Err(());
                }
                buf.clear();
                buf.resize(len, 0);
                reader.read_exact(buf).await.map_err(|_| ())?;
            }
        }
        Ok(serde_json::from_slice(buf).ok())
    }

    /// Removes `id` from `pending` whenever a request returns or its future is dropped.
    struct PendingGuard<'a> {
        pending: &'a Pending,
        id: u64,
    }

    impl Drop for PendingGuard<'_> {
        fn drop(&mut self) {
            lock(self.pending).remove(&self.id);
        }
    }

    /// Multiplexed JSON-RPC 2.0 connection: any number of requests may be in flight, each matched
    /// to its reply by `id`, while a [`PeerHandler`] serves what the remote side initiates.
    ///
    /// A writer task owns the sink and a reader task owns the source. When the reader stops,
    /// every request still waiting fails with [`PeerError::ReadClosed`].
    pub struct JsonRpcPeer {
        write_tx: mpsc::Sender<Vec<u8>>,
        pending: Pending,
        /// Set once the reader task has stopped.
        read_closed: Arc<AtomicBool>,
        next_id: AtomicU64,
        framing: Framing,
    }

    impl std::fmt::Debug for JsonRpcPeer {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("JsonRpcPeer")
                .field("framing", &self.framing)
                .field("closed", &self.is_closed())
                .finish_non_exhaustive()
        }
    }

    impl JsonRpcPeer {
        /// Starts the reader and writer tasks on the current Tokio runtime.
        pub fn spawn<R, W>(
            reader: R,
            mut writer: W,
            framing: Framing,
            max_message_bytes: usize,
            handler: Arc<dyn PeerHandler>,
        ) -> Self
        where
            R: AsyncRead + Unpin + Send + 'static,
            W: AsyncWrite + Unpin + Send + 'static,
        {
            let (write_tx, mut write_rx) = mpsc::channel::<Vec<u8>>(WRITE_QUEUE);
            let (reply_tx, mut reply_rx) = mpsc::channel::<(Vec<u8>, usize)>(REPLY_QUEUE);
            let pending: Pending = Arc::new(Mutex::new(HashMap::new()));
            let read_closed = Arc::new(AtomicBool::new(false));
            let reader_stopped = Arc::new(Notify::new());
            let reply_bytes = Arc::new(AtomicUsize::new(0));
            let max_reply_bytes = max_message_bytes;

            // Dropping `write_rx` when the sink fails or reader closes marks the write side closed
            // and frees queued frames immediately. Server-request replies travel on their own
            // count- and byte-bounded channel and take priority over client traffic.
            let stop_w = Arc::clone(&reader_stopped);
            let closed_w = Arc::clone(&read_closed);
            let reply_bytes_w = Arc::clone(&reply_bytes);
            tokio::spawn(async move {
                loop {
                    if closed_w.load(Ordering::Acquire) {
                        break;
                    }
                    let bytes = tokio::select! {
                        biased;
                        () = stop_w.notified() => break,
                        reply = reply_rx.recv() => match reply {
                            Some((b, reserved)) => {
                                reply_bytes_w.fetch_sub(reserved, Ordering::AcqRel);
                                b
                            }
                            None => break,
                        },
                        req = write_rx.recv() => match req {
                            Some(b) => b,
                            None => break,
                        },
                    };
                    let wrote = tokio::select! {
                        biased;
                        () = stop_w.notified() => false,
                        res = async {
                            writer.write_all(&bytes).await?;
                            writer.flush().await
                        } => res.is_ok(),
                    };
                    if !wrote {
                        break;
                    }
                }
            });

            let closed_r = Arc::clone(&read_closed);
            let pending_r = Arc::clone(&pending);
            let stop_r = Arc::clone(&reader_stopped);
            let reply_bytes_r = Arc::clone(&reply_bytes);
            tokio::spawn(async move {
                let mut reader = BufReader::new(reader);
                let mut buf = Vec::with_capacity(4096);
                loop {
                    match read_message(&mut reader, framing, max_message_bytes, &mut buf).await {
                        Ok(Some(message)) => {
                            if !dispatch(
                                &message,
                                framing,
                                handler.as_ref(),
                                &pending_r,
                                &reply_tx,
                                &reply_bytes_r,
                                max_reply_bytes,
                            ) {
                                break;
                            }
                        }
                        Ok(None) => {}
                        Err(()) => break,
                    }
                }
                // Flag first, drain second, then stop the writer so queued frames drop immediately.
                closed_r.store(true, Ordering::Release);
                for (_, tx) in lock(&pending_r).drain() {
                    let _ = tx.send(Err(PeerError::ReadClosed));
                }
                stop_r.notify_one();
            });

            Self {
                write_tx,
                pending,
                read_closed,
                next_id: AtomicU64::new(1),
                framing,
            }
        }

        /// True once either direction of the stream has stopped.
        pub fn is_closed(&self) -> bool {
            self.read_closed.load(Ordering::Acquire) || self.write_tx.is_closed()
        }

        /// Allocates the id of a request the caller will send with
        /// [`request_with_id`](Self::request_with_id), to derive tokens from it beforehand.
        pub fn reserve_id(&self) -> u64 {
            self.next_id.fetch_add(1, Ordering::Relaxed)
        }

        pub async fn notify(&self, method: &str, params: Value) -> Result<(), PeerError> {
            self.write_tx
                .send(encode(self.framing, &rpc_notify(method, params)))
                .await
                .map_err(|_| PeerError::WriteClosed)
        }

        /// Best-effort non-blocking notification (e.g. `notifications/cancelled` after timeout
        /// or cancel, which must never stall behind a saturated write queue).
        pub fn try_notify(&self, method: &str, params: Value) -> Result<(), PeerError> {
            self.write_tx
                .try_send(encode(self.framing, &rpc_notify(method, params)))
                .map_err(|_| PeerError::WriteClosed)
        }

        /// Sends a request and waits for its reply, `timeout` or `cancel`, whichever comes first.
        pub async fn request(
            &self,
            method: &str,
            params: Value,
            timeout: Duration,
            cancel: impl Future<Output = ()>,
        ) -> Reply {
            self.request_with_id(self.reserve_id(), method, params, timeout, cancel)
                .await
        }

        /// [`request`](Self::request) under an id from [`reserve_id`](Self::reserve_id).
        pub async fn request_with_id(
            &self,
            id: u64,
            method: &str,
            params: Value,
            timeout: Duration,
            cancel: impl Future<Output = ()>,
        ) -> Reply {
            let (tx, mut rx) = oneshot::channel();
            lock(&self.pending).insert(id, tx);
            let _guard = PendingGuard {
                pending: &self.pending,
                id,
            };
            if self.read_closed.load(Ordering::Acquire) {
                return Err(PeerError::ReadClosed);
            }
            let frame = encode(self.framing, &rpc_request(id, method, params));
            let sleep = tokio::time::sleep(timeout);
            tokio::pin!(sleep);
            tokio::pin!(cancel);

            let sent = tokio::select! {
                biased;
                () = &mut cancel => return Err(PeerError::Cancelled),
                () = &mut sleep => return Err(PeerError::Timeout),
                waited = &mut rx => return match waited {
                    Ok(reply) => reply,
                    Err(_) => Err(PeerError::ReadClosed),
                },
                res = self.write_tx.send(frame) => res,
            };
            if sent.is_err() {
                if self.read_closed.load(Ordering::Acquire) {
                    return Err(PeerError::ReadClosed);
                }
                return Err(PeerError::WriteClosed);
            }
            tokio::select! {
                () = &mut cancel => Err(PeerError::Cancelled),
                () = &mut sleep => Err(PeerError::Timeout),
                waited = &mut rx => match waited {
                    Ok(reply) => reply,
                    Err(_) => Err(PeerError::ReadClosed),
                },
            }
        }
    }

    /// Returns `false` if the dedicated reply queue exceeds its slot or byte cap (peer flooded
    /// unread server-initiated requests without draining stdin), closing the reader instead of
    /// blocking it.
    fn dispatch(
        message: &Value,
        framing: Framing,
        handler: &dyn PeerHandler,
        pending: &Pending,
        reply_tx: &mpsc::Sender<(Vec<u8>, usize)>,
        reply_bytes: &AtomicUsize,
        max_reply_bytes: usize,
    ) -> bool {
        let params = message.get("params").unwrap_or(&Value::Null);
        match (
            message.get("method").and_then(Value::as_str),
            message.get("id"),
        ) {
            (Some(method), Some(id)) => {
                let reply = match handler.on_request(method, params) {
                    Ok(result) => rpc_ok(id.clone(), result),
                    Err((code, text)) => rpc_err(id.clone(), code, text),
                };
                let mut frame = encode(framing, &reply);
                frame.shrink_to_fit();
                let reserved = frame.capacity();
                let prev = reply_bytes.fetch_add(reserved, Ordering::AcqRel);
                if prev.saturating_add(reserved) > max_reply_bytes {
                    reply_bytes.fetch_sub(reserved, Ordering::AcqRel);
                    return false;
                }
                match reply_tx.try_send((frame, reserved)) {
                    Ok(()) => true,
                    Err(mpsc::error::TrySendError::Full(_)) => {
                        reply_bytes.fetch_sub(reserved, Ordering::AcqRel);
                        false
                    }
                    Err(mpsc::error::TrySendError::Closed(_)) => {
                        reply_bytes.fetch_sub(reserved, Ordering::AcqRel);
                        true
                    }
                }
            }
            (Some(method), None) => {
                handler.on_notification(method, params);
                true
            }
            (None, Some(id)) => {
                if let Some(tx) = id.as_u64().and_then(|id| lock(pending).remove(&id)) {
                    let _ = tx.send(match message.get("error") {
                        Some(error) => Err(PeerError::Rpc(error.clone())),
                        None => Ok(message.get("result").cloned().unwrap_or(Value::Null)),
                    });
                }
                true
            }
            (None, None) => true,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use serde_json::json;
        use std::future::pending;
        use tokio::io::{DuplexStream, duplex};

        struct Recorder {
            notes: Mutex<Vec<String>>,
        }

        impl PeerHandler for Recorder {
            fn on_request(&self, method: &str, params: &Value) -> Result<Value, (i64, String)> {
                match method {
                    "echo" => Ok(params.clone()),
                    other => Err((-32601, format!("no {other}"))),
                }
            }

            fn on_notification(&self, method: &str, _params: &Value) {
                self.notes
                    .lock()
                    .expect("notes lock")
                    .push(method.to_string());
            }
        }

        fn peer(framing: Framing) -> (JsonRpcPeer, Arc<Recorder>, DuplexStream, DuplexStream) {
            let (to_peer, peer_in) = duplex(1 << 16);
            let (peer_out, from_peer) = duplex(1 << 16);
            let handler = Arc::new(Recorder {
                notes: Mutex::new(Vec::new()),
            });
            let peer = JsonRpcPeer::spawn(
                peer_in,
                peer_out,
                framing,
                1024,
                Arc::clone(&handler) as Arc<dyn PeerHandler>,
            );
            (peer, handler, to_peer, from_peer)
        }

        async fn read_line_json(from_peer: &mut BufReader<DuplexStream>) -> Value {
            let mut line = String::new();
            from_peer.read_line(&mut line).await.expect("read line");
            serde_json::from_str(&line).expect("peer wrote JSON")
        }

        #[tokio::test]
        async fn routes_out_of_order_replies_and_serves_remote_requests() {
            let (peer, handler, mut to_peer, from_peer) = peer(Framing::Lines);
            let mut from_peer = BufReader::new(from_peer);
            let secs = Duration::from_secs(5);

            let (first, second, ()) = tokio::join!(
                peer.request("a", json!({}), secs, pending()),
                peer.request("b", json!({}), secs, pending()),
                async {
                    let one = read_line_json(&mut from_peer).await;
                    let two = read_line_json(&mut from_peer).await;
                    assert_eq!(one["method"], "a");
                    let script = format!(
                        "not json\n{}\n{}\n{}\n{}\n{}\n",
                        rpc_notify("log", json!({})),
                        rpc_request(7, "echo", json!({"x": 1})),
                        rpc_request("s", "nope", Value::Null),
                        rpc_err(two["id"].clone(), -1, "boom"),
                        rpc_ok(one["id"].clone(), json!("first")),
                    );
                    to_peer.write_all(script.as_bytes()).await.expect("script");
                }
            );
            assert_eq!(first.expect("first reply"), json!("first"));
            match second {
                Err(PeerError::Rpc(e)) => assert_eq!(e["message"], "boom"),
                other => panic!("expected an RPC error, got {other:?}"),
            }
            assert_eq!(
                read_line_json(&mut from_peer).await,
                rpc_ok(7, json!({"x": 1}))
            );
            assert_eq!(
                read_line_json(&mut from_peer).await,
                rpc_err("s", -32601, "no nope")
            );
            assert_eq!(*handler.notes.lock().expect("notes"), ["log"]);
        }

        #[tokio::test]
        async fn times_out_cancels_and_fails_waiters_when_the_stream_closes() {
            let (peer, _handler, to_peer, _from_peer) = peer(Framing::Lines);
            let timed_out = peer
                .request("slow", json!({}), Duration::from_millis(20), pending())
                .await;
            assert!(matches!(timed_out, Err(PeerError::Timeout)));
            let cancelled = peer
                .request("slow", json!({}), Duration::from_secs(5), async {})
                .await;
            assert!(matches!(cancelled, Err(PeerError::Cancelled)));
            assert!(lock(&peer.pending).is_empty(), "no waiter may leak");

            let (waiting, ()) = tokio::join!(
                peer.request("never", json!({}), Duration::from_secs(5), pending()),
                async { drop(to_peer) }
            );
            assert!(matches!(waiting, Err(PeerError::ReadClosed)));
            assert!(peer.is_closed());
            let after = peer
                .request("late", json!({}), Duration::from_secs(5), pending())
                .await;
            assert!(matches!(after, Err(PeerError::ReadClosed)));
        }

        #[tokio::test]
        async fn speaks_content_length_framing_and_closes_on_an_oversized_message() {
            let (peer, _handler, mut to_peer, mut from_peer) = peer(Framing::ContentLength);
            let (reply, ()) = tokio::join!(
                peer.request("initialize", json!({}), Duration::from_secs(5), pending()),
                async {
                    let mut head = vec![0u8; 20];
                    from_peer.read_exact(&mut head).await.expect("header");
                    assert!(head.starts_with(b"Content-Length: "), "LSP header");
                    let body = rpc_ok(1, json!({"ok": true})).to_string();
                    let frame =
                        format!("X-Other: 1\r\ncontent-length: {}\r\n\r\n{body}", body.len());
                    to_peer.write_all(frame.as_bytes()).await.expect("reply");
                }
            );
            assert_eq!(reply.expect("reply"), json!({"ok": true}));

            to_peer
                .write_all(b"Content-Length: 4096\r\n\r\n")
                .await
                .expect("oversized header");
            for _ in 0..200 {
                if peer.is_closed() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert!(peer.is_closed(), "a message over the limit ends the stream");
        }

        #[tokio::test]
        async fn dropped_request_and_saturated_writer_enforce_bounds_without_leaks() {
            let (peer, _handler, mut to_peer, _from_peer) = peer(Framing::Lines);

            // Dropping a pending request future immediately removes its waiter.
            let _ = tokio::time::timeout(
                Duration::from_millis(10),
                peer.request("dropped", json!({}), Duration::from_secs(5), pending()),
            )
            .await;
            assert!(
                lock(&peer.pending).is_empty(),
                "dropped future must not leak a pending waiter"
            );

            // Saturate the outgoing duplex buffer + bounded write queue without reading `_from_peer`.
            let big = json!({ "pad": "x".repeat(4096) });
            for _ in 0..(WRITE_QUEUE + 32) {
                let frame = encode(Framing::Lines, &rpc_notify("flood", big.clone()));
                if peer.write_tx.try_send(frame).is_err() {
                    break;
                }
            }
            // Even when write_tx is full, timeout and cancel still take effect promptly.
            let timed_out = peer
                .request("blocked", json!({}), Duration::from_millis(20), pending())
                .await;
            assert!(matches!(timed_out, Err(PeerError::Timeout)));
            let cancelled = peer
                .request("blocked", json!({}), Duration::from_secs(5), async {})
                .await;
            assert!(matches!(cancelled, Err(PeerError::Cancelled)));
            assert!(
                lock(&peer.pending).is_empty(),
                "timed-out and cancelled requests while writer is full must not leak"
            );

            // Incoming server request still parses and queues cleanly on the dedicated reply channel.
            to_peer
                .write_all(format!("{}\n", rpc_request(99, "echo", json!({"ok": 1}))).as_bytes())
                .await
                .expect("write server request");
        }
    }
}
