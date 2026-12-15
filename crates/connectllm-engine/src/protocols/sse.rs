const DEFAULT_MAX_BUFFER_BYTES: usize = 16 * 1024 * 1024;

/// One dispatched Server-Sent Event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseFrame {
    /// The event's `event` field, or `None` when it had none (a default `message` event).
    pub event: Option<String>,
    /// The event's `data` fields, joined with `\n`.
    pub data: String,
}

/// A single Server-Sent Event grew past the parser's byte limit.
///
/// The limit covers the event's accumulated `data` plus any unterminated line still buffered.
/// The parser discards the oversized event; callers should treat the stream as failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("server-sent event exceeds the {limit}-byte limit")]
pub struct SseEventTooLarge {
    /// The parser's byte limit at the time of the overflow.
    pub limit: usize,
}

/// Incremental UTF-8 Server-Sent Events (SSE) parser following the WHATWG event-stream rules.
///
/// - Lines may end in `\r\n`, `\n` or a bare `\r`, split across chunks at any byte.
/// - An event is dispatched on a blank line, and only when it carried at least one `data` field.
/// - A leading UTF-8 byte-order mark is ignored.
/// - At end of stream [`finish`](Self::finish) discards an unterminated event, as the WHATWG
///   rules say; [`finish_event`](Self::finish_event) dispatches one that carries `data`.
/// - One event (its data plus any partial line) may not exceed the byte limit.
/// - `id` and `retry` fields and `:` comment lines are ignored; invalid UTF-8 is replaced with
///   U+FFFD.
#[derive(Debug)]
pub struct SseParser {
    buf: Vec<u8>,
    /// Bytes of `buf` already scanned for a line terminator, so each byte is scanned once.
    scanned: usize,
    max_buffer_bytes: usize,
    /// The previous chunk ended in `\r`; a leading `\n` in the next chunk belongs to that line break.
    pending_cr: bool,
    at_stream_start: bool,
    current_event: Option<String>,
    current_data: String,
    has_data: bool,
}

impl Default for SseParser {
    fn default() -> Self {
        Self {
            buf: Vec::new(),
            scanned: 0,
            max_buffer_bytes: DEFAULT_MAX_BUFFER_BYTES,
            pending_cr: false,
            at_stream_start: true,
            current_event: None,
            current_data: String::new(),
            has_data: false,
        }
    }
}

impl SseParser {
    /// A parser with the default 16 MiB per-event limit.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the per-event byte limit; values below 1024 are raised to 1024.
    pub fn with_max_buffer_bytes(mut self, limit: usize) -> Self {
        self.max_buffer_bytes = limit.max(1024);
        self
    }

    /// Feeds the next chunk of the stream and returns the events it completed, in order.
    ///
    /// # Errors
    ///
    /// Returns [`SseEventTooLarge`] when the event being built exceeds the byte limit. The
    /// parser drops its buffered state, and frames completed earlier in the same chunk are
    /// lost with it; [`push_bytes_partial`](Self::push_bytes_partial) returns them.
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Result<Vec<SseFrame>, SseEventTooLarge> {
        match self.push_bytes_partial(chunk) {
            (frames, None) => Ok(frames),
            (_, Some(err)) => Err(err),
        }
    }

    /// Like [`push_bytes`](Self::push_bytes), but on overflow also returns the events the chunk
    /// completed before it, so a caller can deliver them ahead of the error.
    pub fn push_bytes_partial(
        &mut self,
        mut chunk: &[u8],
    ) -> (Vec<SseFrame>, Option<SseEventTooLarge>) {
        if self.pending_cr {
            self.pending_cr = false;
            if let Some(rest) = chunk.strip_prefix(b"\n") {
                chunk = rest;
            }
        }
        self.buf.extend_from_slice(chunk);
        if self.at_stream_start {
            if self.buf.len() < 3 && b"\xEF\xBB\xBF".starts_with(&self.buf) {
                return (Vec::new(), None);
            }
            self.at_stream_start = false;
            if self.buf.starts_with(b"\xEF\xBB\xBF") {
                self.buf.drain(..3);
            }
        }

        let mut out = Vec::new();
        let mut line_start = 0usize;
        let mut i = self.scanned;
        // Lines are borrowed from the buffer while the event state is updated, so a valid
        // UTF-8 line costs no allocation; only a line that needs U+FFFD replacement does.
        let buf = std::mem::take(&mut self.buf);
        while let Some(offset) = buf[i..].iter().position(|&b| b == b'\n' || b == b'\r') {
            let line_end = i + offset;
            i = line_end + 1;
            if buf[line_end] == b'\r' {
                if i < buf.len() {
                    if buf[i] == b'\n' {
                        i += 1;
                    }
                } else {
                    self.pending_cr = true;
                }
            }
            let line = String::from_utf8_lossy(&buf[line_start..line_end]);
            line_start = i;
            if let Some(frame) = self.process_line(&line) {
                out.push(frame);
            }
            if self.current_data.len() > self.max_buffer_bytes {
                return (out, Some(self.overflow()));
            }
        }
        self.buf = buf;
        self.buf.drain(..line_start);
        self.scanned = self.buf.len();
        if self.current_data.len().saturating_add(self.buf.len()) > self.max_buffer_bytes {
            return (out, Some(self.overflow()));
        }
        (out, None)
    }

    /// Ends the stream. Per the WHATWG rules an unterminated trailing event is discarded,
    /// never dispatched. Returns `true` when such a partial event (or partial line) was dropped.
    pub fn finish(&mut self) -> bool {
        let discarded = !self.buf.is_empty() || self.has_data || self.current_event.is_some();
        self.reset();
        discarded
    }

    /// Ends the stream, dispatching a pending event that carried at least one `data` field.
    ///
    /// The WHATWG rules discard an event the stream ends in the middle of, but servers and
    /// proxies that close right after the last `data:` line, without the blank line, would make
    /// a complete answer look cut off. A final line with no line break is read as a line. Use
    /// [`finish`](Self::finish) to discard instead.
    pub fn finish_event(&mut self) -> Option<SseFrame> {
        if !self.buf.is_empty() {
            let buf = std::mem::take(&mut self.buf);
            let line = String::from_utf8_lossy(&buf).into_owned();
            self.process_line(&line);
        }
        let frame = self.dispatch();
        self.reset();
        frame
    }

    fn overflow(&mut self) -> SseEventTooLarge {
        self.reset();
        SseEventTooLarge {
            limit: self.max_buffer_bytes,
        }
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.scanned = 0;
        self.pending_cr = false;
        self.current_event = None;
        self.current_data.clear();
        self.has_data = false;
    }

    fn process_line(&mut self, line: &str) -> Option<SseFrame> {
        if line.is_empty() {
            return self.dispatch();
        }
        if line.starts_with(':') {
            return None;
        }
        let (field, val) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "event" => self.current_event = Some(val.to_string()),
            "data" => {
                if self.has_data {
                    self.current_data.push('\n');
                }
                self.current_data.push_str(val);
                self.has_data = true;
            }
            _ => {}
        }
        None
    }

    fn dispatch(&mut self) -> Option<SseFrame> {
        let event = self.current_event.take();
        if !self.has_data {
            return None;
        }
        self.has_data = false;
        Some(SseFrame {
            event,
            data: std::mem::take(&mut self.current_data),
        })
    }
}

/// Incremental byte-buffered JSONL line splitter for batch result streams.
#[cfg_attr(
    not(all(feature = "batch", any(feature = "anthropic", feature = "openai"))),
    allow(dead_code)
)]
#[derive(Debug)]
pub(crate) struct JsonlParser {
    buf: Vec<u8>,
    max_buffer_bytes: usize,
}

impl Default for JsonlParser {
    fn default() -> Self {
        Self {
            buf: Vec::new(),
            max_buffer_bytes: DEFAULT_MAX_BUFFER_BYTES,
        }
    }
}

#[cfg_attr(
    not(all(feature = "batch", any(feature = "anthropic", feature = "openai"))),
    allow(dead_code)
)]
impl JsonlParser {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn push_bytes(
        &mut self,
        chunk: &[u8],
    ) -> Result<Vec<String>, connectllm_core::LlmError> {
        let mut lines = vec![];
        for part in chunk.split_inclusive(|b| *b == b'\n') {
            let line = part.strip_suffix(b"\n").unwrap_or(part);
            if self.buf.len().saturating_add(line.len()) > self.max_buffer_bytes {
                return Err(connectllm_core::LlmError::transient(
                    "batch JSONL line exceeds byte limit",
                ));
            }
            self.buf.extend_from_slice(line);
            if part.ends_with(b"\n")
                && let Some(row) = self.finish()?
            {
                lines.push(row);
            }
        }
        Ok(lines)
    }

    pub(crate) fn finish(&mut self) -> Result<Option<String>, connectllm_core::LlmError> {
        let raw = String::from_utf8(std::mem::take(&mut self.buf))
            .map_err(|_| connectllm_core::LlmError::transient("invalid UTF-8 in batch output"))?;
        Ok((!raw.trim().is_empty()).then_some(raw))
    }
}

#[cfg(test)]
mod line_tests {
    use super::*;

    fn frame(event: Option<&str>, data: &str) -> SseFrame {
        SseFrame {
            event: event.map(str::to_string),
            data: data.to_string(),
        }
    }

    /// Feeds `stream` whole and one byte at a time; both must agree.
    fn parse(stream: &[u8]) -> Vec<SseFrame> {
        let whole = SseParser::new().push_bytes(stream).unwrap();
        let mut parser = SseParser::new();
        let mut split = Vec::new();
        for byte in stream {
            split.extend(parser.push_bytes(std::slice::from_ref(byte)).unwrap());
        }
        assert_eq!(whole, split);
        whole
    }

    #[test]
    fn line_endings_multi_line_data_and_invalid_utf8_parse_unchanged() {
        assert_eq!(
            parse(b"\xEF\xBB\xBFevent: a\r\ndata: one\r\ndata:two\r\n\r\n"),
            [frame(Some("a"), "one\ntwo")]
        );
        assert_eq!(
            parse(b"data: x\rdata: y\r\rdata: z\n\n: comment\nid: 1\nretry: 5\n\n"),
            [frame(None, "x\ny"), frame(None, "z")]
        );
        assert_eq!(
            parse(b"data: caf\xC3\xA9 \xFF\xFEend\n\ndata\n\nevent: only\n\n"),
            [
                frame(None, "caf\u{e9} \u{FFFD}\u{FFFD}end"),
                frame(None, "")
            ]
        );
        let mut parser = SseParser::new();
        assert!(parser.push_bytes(b"data: tail").unwrap().is_empty());
        assert!(parser.finish());
    }
    #[test]
    fn finish_event_dispatches_an_unterminated_data_event() {
        let mut parser = SseParser::new();
        assert!(
            parser
                .push_bytes(b"event: e\ndata: tail")
                .unwrap()
                .is_empty()
        );
        assert_eq!(parser.finish_event(), Some(frame(Some("e"), "tail")));
        assert_eq!(parser.finish_event(), None);

        let mut parser = SseParser::new();
        assert!(parser.push_bytes(b"data: a\ndata: b\n").unwrap().is_empty());
        assert_eq!(parser.finish_event(), Some(frame(None, "a\nb")));

        // Nothing pending, or no data field: nothing to dispatch.
        let mut parser = SseParser::new();
        assert!(parser.push_bytes(b"data: x\n\n").unwrap().len() == 1);
        assert_eq!(parser.finish_event(), None);
        let mut parser = SseParser::new();
        assert!(
            parser
                .push_bytes(b"event: only\n: note")
                .unwrap()
                .is_empty()
        );
        assert_eq!(parser.finish_event(), None);
    }
    #[test]
    fn row_limit_is_independent_of_transport_chunk_size() {
        let mut parser = JsonlParser {
            max_buffer_bytes: 3,
            ..Default::default()
        };
        assert_eq!(
            parser.push_bytes(b"one\ntwo\nend\n").unwrap(),
            ["one", "two", "end"]
        );
        parser.push_bytes(b"abc").unwrap();
        assert!(parser.push_bytes(b"d\n").is_err());
    }
}
