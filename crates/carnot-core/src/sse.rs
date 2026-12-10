//! Incremental Server-Sent Events decoding over raw byte chunks.

use std::borrow::Cow;

/// Finds the next blank-line delimiter (`\n\n` or `\r\n\r\n`) in `buf`, as
/// `(frame_len, delimiter_len)`.
pub fn find_frame_end(buf: &[u8]) -> Option<(usize, usize)> {
    let mut i = 0;
    while i + 1 < buf.len() {
        if buf[i] == b'\n' && buf[i + 1] == b'\n' {
            return Some((i, 2));
        }
        if buf[i] == b'\r' && buf[i..].starts_with(b"\r\n\r\n") {
            return Some((i, 4));
        }
        i += 1;
    }
    None
}

/// Value of `field` on one SSE line (`field:value`). The specification removes a single leading
/// space from the value and nothing more.
pub fn field_value<'a>(line: &'a str, field: &str) -> Option<&'a str> {
    let rest = line.strip_prefix(field)?.strip_prefix(':')?;
    Some(rest.strip_prefix(' ').unwrap_or(rest))
}

/// One event: the lines between two blank lines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent<'a> {
    raw: Cow<'a, str>,
}

impl<'a> SseEvent<'a> {
    fn from_bytes(bytes: &'a [u8]) -> Self {
        Self {
            raw: String::from_utf8_lossy(bytes),
        }
    }

    /// The undecoded event text.
    pub fn raw(&self) -> &str {
        &self.raw
    }

    fn fields<'s>(&'s self, field: &'s str) -> impl Iterator<Item = &'s str> {
        self.raw
            .lines()
            .filter_map(move |line| field_value(line.trim_end_matches('\r'), field))
    }

    /// The `data` lines joined with `\n`, or `None` for an event that carries none (comments,
    /// keep-alives, a bare `event:`). Borrowed when the event has a single `data` line.
    pub fn data(&self) -> Option<Cow<'_, str>> {
        let mut lines = self.fields("data");
        let first = lines.next()?;
        let Some(second) = lines.next() else {
            return Some(Cow::Borrowed(first));
        };
        let mut joined = String::with_capacity(first.len() + second.len() + 1);
        joined.push_str(first);
        for line in std::iter::once(second).chain(lines) {
            joined.push('\n');
            joined.push_str(line);
        }
        Some(Cow::Owned(joined))
    }

    /// The last `event` field, or `None` for a default (`message`) event.
    pub fn event(&self) -> Option<&str> {
        self.fields("event").last()
    }
}

/// Splits a byte stream into SSE events (or raw lines) as chunks arrive.
///
/// Consumed bytes are dropped once per [`push`](Self::push), not once per event, and a partial
/// event is never scanned twice, so a long event delivered in small chunks stays linear.
#[derive(Debug, Default)]
pub struct SseDecoder {
    buf: Vec<u8>,
    /// Start of the bytes no event or line has returned yet.
    head: usize,
    /// Offset below which `buf` is known to hold no terminator.
    scanned: usize,
}

impl SseDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a chunk read from the transport.
    pub fn push(&mut self, chunk: &[u8]) {
        if self.head > 0 {
            self.buf.drain(..self.head);
            self.scanned = self.scanned.saturating_sub(self.head);
            self.head = 0;
        }
        self.buf.extend_from_slice(chunk);
    }

    /// Bytes buffered and not yet returned: callers cap it against unbounded events.
    pub fn pending_len(&self) -> usize {
        self.buf.len() - self.head
    }

    /// The next complete event, if the buffer holds its terminating blank line.
    pub fn next_event(&mut self) -> Option<SseEvent<'_>> {
        // A `\r\n\r\n` delimiter may straddle the previous scan limit by up to three bytes.
        let from = self.scanned.saturating_sub(3).max(self.head);
        let Some((len, delim)) = find_frame_end(&self.buf[from..]) else {
            self.scanned = self.buf.len();
            return None;
        };
        let start = self.head;
        let end = from + len;
        self.head = end + delim;
        self.scanned = self.head;
        Some(SseEvent::from_bytes(&self.buf[start..end]))
    }

    /// The next complete line without its `\n`, for servers that do not separate events with a
    /// blank line. Use either this or [`next_event`](Self::next_event) on one stream.
    pub fn next_line(&mut self) -> Option<Cow<'_, str>> {
        let from = self.scanned.max(self.head);
        let Some(offset) = self.buf[from..].iter().position(|&b| b == b'\n') else {
            self.scanned = self.buf.len();
            return None;
        };
        let start = self.head;
        let end = from + offset;
        self.head = end + 1;
        self.scanned = self.head;
        Some(String::from_utf8_lossy(&self.buf[start..end]))
    }

    /// At end of stream, the trailing bytes no terminator followed, as a final event.
    pub fn finish(&mut self) -> Option<SseEvent<'_>> {
        let start = self.head;
        self.head = self.buf.len();
        self.scanned = self.head;
        (start < self.buf.len()).then(|| SseEvent::from_bytes(&self.buf[start..]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn events(dec: &mut SseDecoder) -> Vec<Option<String>> {
        let mut out = Vec::new();
        while let Some(ev) = dec.next_event() {
            out.push(ev.data().map(Cow::into_owned));
        }
        out
    }

    #[test]
    fn finds_lf_and_crlf_delimiters() {
        assert_eq!(find_frame_end(b"data: {}\n\nrest"), Some((8, 2)));
        assert_eq!(find_frame_end(b"data: {}\r\n\r\nrest"), Some((8, 4)));
        assert_eq!(find_frame_end(b"data: {}\r\n"), None);
    }

    #[test]
    fn strips_exactly_one_leading_space_from_a_field() {
        assert_eq!(field_value("data: x", "data"), Some("x"));
        assert_eq!(field_value("data:x", "data"), Some("x"));
        assert_eq!(field_value("data:  x", "data"), Some(" x"));
        assert_eq!(field_value("database: x", "data"), None);
        assert_eq!(field_value(": comment", "data"), None);
    }

    #[test]
    fn decodes_events_split_at_every_byte_boundary() {
        let wire =
            "event: a\ndata: {\"n\":1}\n\n: ping\n\ndata: l1\r\ndata:  l2\r\n\r\ndata: é\n\n";
        let expected = vec![
            Some("{\"n\":1}".to_string()),
            None,
            Some("l1\n l2".to_string()),
            Some("é".to_string()),
        ];
        for split in 1..wire.len() {
            let mut dec = SseDecoder::new();
            let mut got = Vec::new();
            for chunk in wire.as_bytes().chunks(split) {
                dec.push(chunk);
                got.extend(events(&mut dec));
            }
            assert_eq!(got, expected, "chunk size {split}");
            assert_eq!(dec.pending_len(), 0, "chunk size {split}");
            assert!(dec.finish().is_none(), "chunk size {split}");
        }
    }

    #[test]
    fn exposes_the_event_name_and_the_unterminated_tail() {
        let mut dec = SseDecoder::new();
        dec.push(b"event: endpoint\ndata: /messages\n\ndata: tail");
        let first = dec.next_event().expect("first event");
        assert_eq!(first.event(), Some("endpoint"));
        assert_eq!(first.data().as_deref(), Some("/messages"));
        assert!(dec.next_event().is_none());
        assert_eq!(dec.pending_len(), 10);
        let tail = dec.finish().expect("tail");
        assert_eq!(tail.data().as_deref(), Some("tail"));
        assert!(dec.finish().is_none());
    }

    #[test]
    fn yields_lines_for_streams_without_blank_separators() {
        let mut dec = SseDecoder::new();
        dec.push(b"data: a\r\ndata: b\nda");
        assert_eq!(dec.next_line().as_deref(), Some("data: a\r"));
        assert_eq!(dec.next_line().as_deref(), Some("data: b"));
        assert_eq!(dec.next_line(), None);
        dec.push(b"ta: c");
        assert_eq!(dec.next_line(), None);
        assert_eq!(dec.finish().expect("tail").raw(), "data: c");
    }
}
