//! Incremental Server-Sent Events decoding over raw byte chunks.

use std::borrow::Cow;

/// Finds the next SSE blank-line delimiter (two consecutive EOLs where an EOL is `\r\n`, `\n`,
/// or `\r`) in `buf`, returning `(frame_len, delimiter_len)`.
///
/// Delimiters ending in `\r` (`\r\r`, `\n\r`, `\r\n\r`) match immediately even at the end of a
/// buffer so streaming callers never stall waiting for a trailing `\n`; [`SseDecoder`] pairs this
/// with a `skip_lf` flag that consumes a following `\n` if one arrives in the next chunk.
pub fn find_frame_end(buf: &[u8]) -> Option<(usize, usize)> {
    let mut i = 0;
    while i + 1 < buf.len() {
        match (buf[i], buf[i + 1]) {
            (b'\n', b'\n') => return Some((i, 2)),
            (b'\n' | b'\r', b'\r') => {
                let delim = if i + 2 < buf.len() && buf[i + 2] == b'\n' {
                    3
                } else {
                    2
                };
                return Some((i, delim));
            }
            (b'\r', b'\n') => {
                if i + 2 < buf.len() {
                    if buf[i + 2] == b'\n' {
                        return Some((i, 3));
                    }
                    if buf[i + 2] == b'\r' {
                        let delim = if i + 3 < buf.len() && buf[i + 3] == b'\n' {
                            4
                        } else {
                            3
                        };
                        return Some((i, delim));
                    }
                }
                i += 2;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Splits SSE text on any WHATWG line ending (`\r\n`, `\n`, or standalone `\r`).
fn sse_lines(text: &str) -> impl Iterator<Item = &str> {
    let bytes = text.as_bytes();
    let mut pos = 0;
    std::iter::from_fn(move || {
        if pos >= bytes.len() {
            return None;
        }
        let start = pos;
        while pos < bytes.len() && bytes[pos] != b'\n' && bytes[pos] != b'\r' {
            pos += 1;
        }
        let line = &text[start..pos];
        if pos < bytes.len() {
            if bytes[pos] == b'\r' && pos + 1 < bytes.len() && bytes[pos + 1] == b'\n' {
                pos += 2;
            } else {
                pos += 1;
            }
        }
        Some(line)
    })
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
        sse_lines(&self.raw).filter_map(move |line| field_value(line, field))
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
    /// True when the previous delimiter ended on `\r`, so a single leading `\n` on the next
    /// chunk completes that `\r\n` instead of starting an empty line.
    skip_lf: bool,
}

impl SseDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    fn consume_pending_lf(&mut self) {
        if self.skip_lf && self.head < self.buf.len() {
            if self.buf[self.head] == b'\n' {
                self.head += 1;
                self.scanned = self.scanned.max(self.head);
            }
            self.skip_lf = false;
        }
    }

    /// Appends a chunk read from the transport.
    pub fn push(&mut self, chunk: &[u8]) {
        if self.head > 0 {
            self.buf.drain(..self.head);
            self.scanned = self.scanned.saturating_sub(self.head);
            self.head = 0;
        }
        self.buf.extend_from_slice(chunk);
        self.consume_pending_lf();
    }

    /// Bytes buffered and not yet returned: callers cap it against unbounded events.
    pub fn pending_len(&self) -> usize {
        self.buf.len() - self.head
    }

    /// The next complete event, if the buffer holds its terminating blank line.
    pub fn next_event(&mut self) -> Option<SseEvent<'_>> {
        self.consume_pending_lf();
        // A `\r\n\r\n` delimiter may straddle the previous scan limit by up to three bytes.
        let from = self.scanned.saturating_sub(3).max(self.head);
        let Some((len, delim)) = find_frame_end(&self.buf[from..]) else {
            self.scanned = self.buf.len();
            return None;
        };
        let start = self.head;
        let end = from + len;
        let delim_end = end + delim;
        self.skip_lf = self.buf[delim_end - 1] == b'\r';
        self.head = delim_end;
        self.scanned = self.head;
        Some(SseEvent::from_bytes(&self.buf[start..end]))
    }

    /// The next complete line without its EOL (`\r\n`, `\n`, or `\r`), for servers that do not
    /// separate events with a blank line. Use either this or [`next_event`](Self::next_event) on
    /// one stream.
    pub fn next_line(&mut self) -> Option<Cow<'_, str>> {
        self.consume_pending_lf();
        let from = self.scanned.max(self.head);
        let Some(offset) = self.buf[from..]
            .iter()
            .position(|&b| b == b'\n' || b == b'\r')
        else {
            self.scanned = self.buf.len();
            return None;
        };
        let start = self.head;
        let end = from + offset;
        if self.buf[end] == b'\r' {
            if end + 1 < self.buf.len() && self.buf[end + 1] == b'\n' {
                self.head = end + 2;
                self.skip_lf = false;
            } else {
                self.head = end + 1;
                self.skip_lf = true;
            }
        } else {
            self.head = end + 1;
            self.skip_lf = false;
        }
        self.scanned = self.head;
        Some(String::from_utf8_lossy(&self.buf[start..end]))
    }

    /// At end of stream, the trailing bytes no terminator followed, as a final event.
    pub fn finish(&mut self) -> Option<SseEvent<'_>> {
        self.consume_pending_lf();
        let start = self.head;
        self.head = self.buf.len();
        self.scanned = self.head;
        self.skip_lf = false;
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
        assert_eq!(find_frame_end(b"data: {}\n\r\nrest"), Some((8, 3)));
        assert_eq!(find_frame_end(b"data: {}\r\n\nrest"), Some((8, 3)));
        assert_eq!(find_frame_end(b"data: {}\r\rrest"), Some((8, 2)));
        assert_eq!(find_frame_end(b"data: {}\r\r\nrest"), Some((8, 3)));
        assert_eq!(find_frame_end(b"data: {}\r\n"), None);
    }

    #[test]
    fn decodes_mixed_and_cr_only_line_endings_at_every_byte_boundary() {
        let wire = "data: a\n\r\ndata: b\r\n\ndata: c1\rdata: c2\r\rdata: d\r\r\ndata: e\n\n";
        let expected = vec![
            Some("a".to_string()),
            Some("b".to_string()),
            Some("c1\nc2".to_string()),
            Some("d".to_string()),
            Some("e".to_string()),
        ];
        for split in 1..wire.len() {
            let mut dec = SseDecoder::new();
            let mut got = Vec::new();
            for chunk in wire.as_bytes().chunks(split) {
                dec.push(chunk);
                got.extend(events(&mut dec));
            }
            if let Some(tail) = dec.finish()
                && let Some(d) = tail.data()
            {
                got.push(Some(d.into_owned()));
            }
            assert_eq!(got, expected, "chunk size {split}");
        }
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
        dec.push(b"data: a\r\ndata: b\rdata: c\nda");
        assert_eq!(dec.next_line().as_deref(), Some("data: a"));
        assert_eq!(dec.next_line().as_deref(), Some("data: b"));
        assert_eq!(dec.next_line().as_deref(), Some("data: c"));
        assert_eq!(dec.next_line(), None);
        dec.push(b"ta: d\r");
        assert_eq!(dec.next_line().as_deref(), Some("data: d"));
        dec.push(b"\ndata: e");
        assert_eq!(dec.next_line(), None);
        assert_eq!(dec.finish().expect("tail").raw(), "data: e");
    }

    #[test]
    fn emits_cr_cr_event_immediately_without_waiting_for_another_byte() {
        let mut dec = SseDecoder::new();
        dec.push(b"data: instant\r\r");
        let ev = dec.next_event().expect("must emit immediately on \\r\\r");
        assert_eq!(ev.data().as_deref(), Some("instant"));
        assert_eq!(dec.pending_len(), 0);
        // A following `\n` completes `\r\r\n` cleanly instead of leaving a stray byte.
        dec.push(b"\n");
        assert_eq!(dec.pending_len(), 0);
        assert!(dec.finish().is_none());
    }
}
