//! Native OpenAI model resources. Enable `openai-native` for multipart uploads,
//! streaming HTTP responses and duplex sessions. Use the normal Client for routed
//! chat, retries, budgets, caching or recording. These calls go directly to one
//! explicitly configured API and never retry a billable action.
use connectllm_core::{SecretString, TrustedHostPolicy};
use futures_util::{SinkExt, StreamExt};
use http::{HeaderValue, Method, header::AUTHORIZATION};
use reqwest::{Client, Response, multipart::Form};
use serde_json::{Value, json};
use std::{path::Path, sync::Arc, time::Duration};
use tokio::net::TcpStream;
use tokio_tungstenite::{
    Connector, MaybeTlsStream, WebSocketStream,
    tungstenite::{Message, client::IntoClientRequest, protocol::WebSocketConfig},
};
use url::Url;

/// A direct resource operation failed.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid OpenAI request: {0}")]
    Invalid(&'static str),
    #[error("OpenAI HTTP {status} (request {request_id}, code {code})")]
    Api {
        status: u16,
        request_id: String,
        code: String,
    },
    #[error(transparent)]
    Transport(reqwest::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("OpenAI socket: {0}")]
    Socket(#[from] Box<tokio_tungstenite::tungstenite::Error>),
    #[error("OpenAI socket timed out")]
    Timeout,
}

impl From<reqwest::Error> for Error {
    fn from(error: reqwest::Error) -> Self {
        Self::Transport(error.without_url())
    }
}

/// Native APIs use the versioned base URL, typically `https://api.openai.com/v1`.
#[derive(Clone)]
pub struct OpenAi {
    base: Url,
    token: SecretString,
    http: Client,
}

fn segment(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 512
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':'))
        && !matches!(s, "." | "..")
}

fn label(value: Option<&str>) -> String {
    value.filter(|s| segment(s)).unwrap_or("unknown").to_owned()
}

impl OpenAi {
    /// Create one or more images. Model-specific options are forwarded intact.
    pub async fn images(&self, body: &Value) -> Result<Response, Error> {
        self.request(Method::POST, "images/generations", &[], Some(body))
            .await
    }

    /// Synthesize speech. The response body contains audio unless SSE was requested.
    pub async fn speech(&self, body: &Value) -> Result<Response, Error> {
        self.request(Method::POST, "audio/speech", &[], Some(body))
            .await
    }

    /// Transcribe an explicit audio file with optional model-specific fields.
    pub async fn transcribe(
        &self,
        model: &str,
        audio: &Path,
        fields: &[(&str, &str)],
    ) -> Result<Response, Error> {
        let mut options = vec![("model", Self::id(model)?)];
        options.extend_from_slice(fields);
        self.upload("audio/transcriptions", &options, &[("file", audio)])
            .await
    }

    /// Upload to Files, for example with purpose "batch" or "assistants".
    pub async fn file(&self, purpose: &str, path: &Path) -> Result<Response, Error> {
        self.upload(
            "files",
            &[("purpose", Self::id(purpose)?)],
            &[("file", path)],
        )
        .await
    }

    /// Create a hosted vector store from uploaded file IDs. Indexing is asynchronous.
    pub async fn vector_store(&self, name: &str, ids: &[String]) -> Result<Response, Error> {
        for id in ids {
            Self::id(id)?;
        }
        self.request(
            Method::POST,
            "vector_stores",
            &[],
            Some(&json!({"name":name,"file_ids":ids})),
        )
        .await
    }

    /// Query an indexed store with native filters and ranking options.
    pub async fn search(&self, id: &str, body: &Value) -> Result<Response, Error> {
        self.request(
            Method::POST,
            &format!("vector_stores/{}/search", Self::id(id)?),
            &[],
            Some(body),
        )
        .await
    }

    /// Pin the API host. HTTP is allowed only for loopback tests and local servers.
    pub fn new(base: &str, token: impl Into<SecretString>) -> Result<Self, Error> {
        let bad =
            Error::Invalid("expected a trusted API base with no credentials, query or fragment");
        let url = Url::parse(base).map_err(|_| Error::Invalid("malformed base URL"))?;
        if !matches!(url.scheme(), "https" | "http")
            || url.query().is_some()
            || url.fragment().is_some()
            || !url.username().is_empty()
            || url.password().is_some()
            || TrustedHostPolicy::for_base_url(base)
                .and_then(|p| p.validate_url(base))
                .is_err()
        {
            return Err(bad);
        }
        let token = token.into();
        if token.is_empty() || token.expose_secret().bytes().any(|b| !b.is_ascii_graphic()) {
            return Err(Error::Invalid("missing or invalid API key"));
        }
        let http = Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .connect_timeout(Duration::from_secs(15))
            .read_timeout(Duration::from_secs(300))
            .timeout(Duration::from_secs(1800))
            .build()?;
        Ok(Self {
            base: url,
            token,
            http,
        })
    }

    fn url(&self, path: &str) -> Result<Url, Error> {
        if !path.split('/').all(segment) {
            return Err(Error::Invalid("invalid resource path"));
        }
        let mut url = self.base.clone();
        url.path_segments_mut()
            .map_err(|_| Error::Invalid("invalid base"))?
            .pop_if_empty()
            .extend(path.split('/'));
        Ok(url)
    }

    /// Validate an individual ID before inserting it into a resource path.
    pub fn id(id: &str) -> Result<&str, Error> {
        if segment(id) {
            Ok(id)
        } else {
            Err(Error::Invalid("invalid resource ID"))
        }
    }

    /// Send a native JSON request, including model-specific fields and SSE streams.
    /// Paths are relative to the versioned base. Read the returned body incrementally.
    pub async fn request(
        &self,
        method: Method,
        path: &str,
        query: &[(&str, &str)],
        body: Option<&Value>,
    ) -> Result<Response, Error> {
        let mut req = self
            .http
            .request(method, self.url(path)?)
            .query(query)
            .bearer_auth(self.token.expose_secret());
        if let Some(value) = body {
            req = req.json(value);
        }
        checked(req.send().await?).await
    }

    /// Stream local files to a multipart operation such as audio/transcriptions,
    /// images/edits or files. Only explicit file arguments are opened.
    pub async fn upload(
        &self,
        path: &str,
        fields: &[(&str, &str)],
        files: &[(&str, &Path)],
    ) -> Result<Response, Error> {
        let url = self.url(path)?;
        let mut form = Form::new();
        for &(k, v) in fields {
            form = form.text(k.to_owned(), v.to_owned());
        }
        for &(k, file) in files {
            if !tokio::fs::metadata(file).await?.is_file() {
                return Err(Error::Invalid("expected a regular file"));
            }
            form = form.file(k.to_owned(), file).await?;
        }
        checked(
            self.http
                .post(url)
                .bearer_auth(self.token.expose_secret())
                .multipart(form)
                .send()
                .await?,
        )
        .await
    }

    /// Submit an explicitly stored background response for later retrieval.
    pub async fn background(&self, mut body: Value) -> Result<Response, Error> {
        if !body.is_object()
            || body.get("stream").is_some_and(|v| v != false)
            || body.get("store").is_some_and(|v| v != true)
        {
            return Err(Error::Invalid(
                "background submission requires storage and non-streaming JSON",
            ));
        }
        body["background"] = json!(true);
        body["store"] = json!(true);
        self.request(Method::POST, "responses", &[], Some(&body))
            .await
    }

    /// Create a batch from an already uploaded JSONL file.
    pub async fn batch(&self, input_file_id: &str, endpoint: &str) -> Result<Response, Error> {
        if !matches!(
            endpoint,
            "/v1/responses"
                | "/v1/chat/completions"
                | "/v1/embeddings"
                | "/v1/completions"
                | "/v1/moderations"
                | "/v1/images/generations"
                | "/v1/images/edits"
        ) {
            return Err(Error::Invalid("unsupported batch endpoint"));
        }
        let body = json!({"input_file_id":Self::id(input_file_id)?,"endpoint":endpoint,"completion_window":"24h"});
        self.request(Method::POST, "batches", &[], Some(&body))
            .await
    }

    /// Connect to a duplex JSON event endpoint. No redirects, reconnects or audio capture.
    pub async fn connect(
        &self,
        endpoint: SocketApi<'_>,
        safety_id: Option<&str>,
    ) -> Result<Session, Error> {
        let mut url = match endpoint {
            SocketApi::Realtime(model) => {
                let mut url = self.url("realtime")?;
                url.query_pairs_mut().append_pair("model", Self::id(model)?);
                url
            }
            SocketApi::Responses => self.url("responses")?,
            SocketApi::Live => self.url("live/sessions")?,
        };
        let secure = url.scheme() == "https";
        url.set_scheme(if secure { "wss" } else { "ws" })
            .map_err(|()| Error::Invalid("invalid socket URL"))?;
        let mut req = url.as_str().into_client_request().map_err(Box::new)?;
        let mut auth = HeaderValue::from_str(&format!("Bearer {}", self.token.expose_secret()))
            .map_err(|_| Error::Invalid("invalid API key"))?;
        auth.set_sensitive(true);
        req.headers_mut().insert(AUTHORIZATION, auth);
        if let Some(id) = safety_id {
            if id.is_empty() || id.len() > 128 {
                return Err(Error::Invalid("invalid safety identifier"));
            }
            req.headers_mut().insert(
                "openai-safety-identifier",
                HeaderValue::from_str(id)
                    .map_err(|_| Error::Invalid("invalid safety identifier"))?,
            );
        }
        let tls = if secure {
            let certs = tokio::task::spawn_blocking(rustls_native_certs::load_native_certs)
                .await
                .map_err(|_| Error::Invalid("could not load trust roots"))?;
            let mut roots = rustls::RootCertStore::empty();
            roots.add_parsable_certificates(certs.certs);
            if roots.is_empty() {
                return Err(Error::Invalid("no trusted certificates"));
            }
            let config = rustls::ClientConfig::builder_with_provider(Arc::new(
                rustls::crypto::aws_lc_rs::default_provider(),
            ))
            .with_safe_default_protocol_versions()
            .map_err(|_| Error::Invalid("TLS configuration"))?
            .with_root_certificates(roots)
            .with_no_client_auth();
            Some(Connector::Rustls(Arc::new(config)))
        } else {
            None
        };
        let config = WebSocketConfig::default()
            .max_message_size(Some(16 << 20))
            .max_frame_size(Some(16 << 20));
        let (socket, _) = tokio::time::timeout(
            Duration::from_secs(20),
            tokio_tungstenite::connect_async_tls_with_config(req, Some(config), true, tls),
        )
        .await
        .map_err(|_| Error::Timeout)?
        .map_err(|error| match error {
            // A rejected upgrade can include cookies and a response body in Debug.
            tokio_tungstenite::tungstenite::Error::Http(response) => Error::Api {
                status: response.status().as_u16(),
                request_id: label(
                    response
                        .headers()
                        .get("x-request-id")
                        .and_then(|h| h.to_str().ok()),
                ),
                code: "unknown".into(),
            },
            other => Error::Socket(Box::new(other)),
        })?;
        Ok(Session(socket))
    }
}

/// Error payloads may echo user data. Only report a bounded code and request ID.
async fn checked(mut response: Response) -> Result<Response, Error> {
    if response.status().is_success() {
        return Ok(response);
    }
    let status = response.status().as_u16();
    let request_id = label(
        response
            .headers()
            .get("x-request-id")
            .and_then(|h| h.to_str().ok()),
    );
    let mut buf = Vec::new();
    while let Ok(Some(chunk)) = response.chunk().await {
        if buf.len() + chunk.len() > 65536 {
            break;
        }
        buf.extend_from_slice(&chunk);
    }
    let body: Value = serde_json::from_slice(&buf).unwrap_or_default();
    let code = label(body.pointer("/error/code").and_then(Value::as_str));
    Err(Error::Api {
        status,
        request_id,
        code,
    })
}

/// OpenAI event protocols.
pub enum SocketApi<'a> {
    Realtime(&'a str),
    Responses,
    Live,
}

/// One duplex session. Incoming events are returned intact, including tool calls.
pub struct Session(WebSocketStream<MaybeTlsStream<TcpStream>>);
impl Session {
    pub async fn send(&mut self, event: &Value) -> Result<(), Error> {
        if event["type"].as_str().is_none_or(str::is_empty) {
            return Err(Error::Invalid("expected an event type"));
        }
        let wire = serde_json::to_string(event)?;
        if wire.len() > 16 << 20 {
            return Err(Error::Invalid("event exceeds 16 MiB"));
        }
        self.0
            .send(Message::Text(wire.into()))
            .await
            .map_err(Box::new)?;
        Ok(())
    }
    pub async fn receive(&mut self) -> Result<Option<Value>, Error> {
        while let Some(event) = self.0.next().await {
            match event.map_err(Box::new)? {
                Message::Text(text) => return Ok(Some(serde_json::from_str(&text)?)),
                Message::Close(frame) => {
                    // Tungstenite queues the close reply until the next write or flush.
                    self.0.flush().await.map_err(Box::new)?;
                    if frame.is_some_and(|f| !matches!(u16::from(f.code), 1000 | 1001)) {
                        return Err(Error::Invalid("abnormal socket close"));
                    }
                    return Ok(None);
                }
                Message::Ping(_) => self.0.flush().await.map_err(Box::new)?,
                Message::Pong(_) => {}
                _ => return Err(Error::Invalid("expected a JSON socket event")),
            }
        }
        Ok(None)
    }
    pub async fn close(&mut self) -> Result<(), Error> {
        self.0.close(None).await.map_err(Box::new)?;
        Ok(())
    }
}
