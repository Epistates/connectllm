//! Helpers shared by the engine's integration tests and its in-crate unit tests (`src/tests`
//! includes this file): a loopback HTTP server that records requests, and temporary
//! directories. It must not name `connectllm_engine`, so it compiles in both places.
#![allow(dead_code)]

use serde_json::Value;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

static TEST_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// A fresh directory under the system temp dir, removed on drop.
pub(super) struct TempDirGuard(PathBuf);

impl TempDirGuard {
    pub(super) fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let seq = TEST_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("connectllm_test_{prefix}_{nanos}_{seq}"));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    pub(super) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// One request the mock server received.
#[derive(Debug, Clone)]
pub(super) struct CapturedReq {
    pub method: String,
    pub target: String,
    pub headers: HashMap<String, String>,
    pub body: Vec<u8>,
}

impl CapturedReq {
    /// The body parsed as JSON, or `Value::Null` when it isn't JSON.
    pub(super) fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or(Value::Null)
    }
}

pub(super) struct MockResp {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl MockResp {
    pub(super) fn json(status: u16, val: Value) -> Self {
        Self::text(
            status,
            "application/json",
            serde_json::to_vec(&val).unwrap(),
        )
    }

    pub(super) fn text(status: u16, content_type: &str, body: impl Into<Vec<u8>>) -> Self {
        Self {
            status,
            headers: vec![("content-type".into(), content_type.into())],
            body: body.into(),
        }
    }
}

/// A loopback HTTP/1.1 server that answers each connection with `handler(request, index)`,
/// records the requests, and stops when dropped.
pub(super) struct MockHttpServer {
    pub base_url: String,
    pub requests: Arc<Mutex<Vec<CapturedReq>>>,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl MockHttpServer {
    pub(super) fn start<F>(handler: F) -> Self
    where
        F: Fn(&CapturedReq, usize) -> MockResp + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind localhost");
        listener
            .set_nonblocking(true)
            .expect("set_nonblocking on mock TcpListener");
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let (requests_bg, stop_bg) = (requests.clone(), stop.clone());
        let count = AtomicUsize::new(0);

        let handle = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        let req = read_http_request(&mut stream);
                        requests_bg.lock().unwrap().push(req.clone());
                        let resp = handler(&req, count.fetch_add(1, Ordering::SeqCst));
                        write_http_response(&mut stream, resp);
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            base_url,
            requests,
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for MockHttpServer {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            self.stop.store(true, Ordering::SeqCst);
            let _ = handle.join();
        }
    }
}

/// A [`MockHttpServer`] that keeps serving until the test binary exits: its base URL and the
/// requests it records.
pub(super) fn spawn_mock_server<F>(handler: F) -> (String, Arc<Mutex<Vec<CapturedReq>>>)
where
    F: Fn(&CapturedReq) -> MockResp + Send + Sync + 'static,
{
    let mut server = MockHttpServer::start(move |req, _| handler(req));
    server.handle.take();
    (server.base_url.clone(), server.requests.clone())
}

/// Writes `resp`. A `content-length` header in `resp.headers` replaces the body's length, so
/// a handler can declare more than it sends and cut the connection mid-body.
fn write_http_response(stream: &mut TcpStream, resp: MockResp) {
    let declared = resp
        .headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        .map_or_else(|| resp.body.len().to_string(), |(_, v)| v.clone());
    let mut head = format!(
        "HTTP/1.1 {} OK\r\nContent-Length: {declared}\r\nConnection: close\r\n",
        resp.status
    );
    for (k, v) in resp
        .headers
        .into_iter()
        .filter(|(k, _)| !k.eq_ignore_ascii_case("content-length"))
    {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(&resp.body);
    let _ = stream.flush();
}

fn read_http_request(stream: &mut TcpStream) -> CapturedReq {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut tmp).unwrap_or(0);
        if n == 0 {
            break buf.len();
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let header_text = String::from_utf8_lossy(&buf[..header_end.min(buf.len())]);
    let mut lines = header_text.split("\r\n");
    let first = lines.next().unwrap_or("");
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("").to_string();

    let mut headers = HashMap::new();
    let mut content_len = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if kl == "content-length" {
                content_len = val.parse().unwrap_or(0);
            }
            headers.insert(kl, val);
        }
    }

    let mut body = buf[header_end.min(buf.len())..].to_vec();
    while body.len() < content_len {
        let n = stream.read(&mut tmp).unwrap_or(0);
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_len);

    CapturedReq {
        method,
        target,
        headers,
        body,
    }
}
