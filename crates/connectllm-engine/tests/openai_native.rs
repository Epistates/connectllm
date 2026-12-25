#![cfg(feature = "openai-native")]
mod common;
use common::{MockResp, TempDirGuard, spawn_mock_server};
use connectllm_engine::openai::{OpenAi, SocketApi};
use futures_util::{SinkExt, StreamExt};
use http::Method;
use serde_json::json;
use tokio_tungstenite::tungstenite::Message;

#[tokio::test]
async fn resource_lifecycle_and_upload() {
    let (url, log) = spawn_mock_server(|_| MockResp::json(200, json!({"id":"ok"})));
    let api = OpenAi::new(&format!("{url}/v1/"), "test").unwrap();
    api.background(json!({"model":"m","input":"q"}))
        .await
        .unwrap();
    api.batch("file-abc", "/v1/responses").await.unwrap();
    let dir = TempDirGuard::new("upload");
    let path = dir.path().join("example.txt");
    std::fs::write(&path, "exact bytes").unwrap();
    api.upload("files", &[("purpose", "assistants")], &[("file", &path)])
        .await
        .unwrap();
    api.request(
        Method::GET,
        "vector_stores/vs_a/files",
        &[("limit", "10")],
        None,
    )
    .await
    .unwrap();
    let log = log.lock().unwrap();
    assert_eq!(log.len(), 4);
    assert!(
        log.iter()
            .all(|r| r.headers["authorization"] == "Bearer test")
    );
    assert_eq!(log[0].target, "/v1/responses");
    assert_eq!(
        log[0].json(),
        json!({"model":"m","input":"q","store":true,"background":true})
    );
    assert_eq!(log[1].target, "/v1/batches");
    assert_eq!(log[1].json()["completion_window"], "24h");
    let form = String::from_utf8_lossy(&log[2].body);
    assert!(
        form.contains("exact bytes") && form.contains("assistants") && form.contains("example.txt")
    );
    assert_eq!(log[3].target, "/v1/vector_stores/vs_a/files?limit=10");
}
#[tokio::test]
async fn refuse_unsafe_inputs_and_do_not_follow_redirects() {
    for bad in [
        "http://example.org",
        "https://key@example.org",
        "https://example.org?x=1",
    ] {
        assert!(OpenAi::new(bad, "test").is_err());
    }
    let (url, log) = spawn_mock_server(|_| MockResp {
        status: 307,
        headers: vec![("Location".into(), "/other".into())],
        body: vec![],
    });
    let api = OpenAi::new(&url, "test").unwrap();
    for path in ["//other", "a/..", "%2f", "https://example.org", "files?id"] {
        assert!(api.request(Method::GET, path, &[], None).await.is_err());
    }
    assert!(api.background(json!({"store":false})).await.is_err());
    assert!(api.request(Method::GET, "models", &[], None).await.is_err());
    assert_eq!(log.lock().unwrap().len(), 1);
}
#[tokio::test]
async fn duplex_events() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let api = OpenAi::new(
        &format!("http://{}/v1", listener.local_addr().unwrap()),
        "test",
    )
    .unwrap();
    let server = tokio::spawn(async move {
        let (socket, _) = listener.accept().await.unwrap();
        let mut ws = tokio_tungstenite::accept_hdr_async(socket, |req: &http::Request<()>, res| {
            assert_eq!(req.uri(), "/v1/realtime?model=demo");
            assert_eq!(req.headers()["authorization"], "Bearer test");
            assert_eq!(req.headers()["openai-safety-identifier"], "user-1");
            Ok(res)
        })
        .await
        .unwrap();
        let event = ws.next().await.unwrap().unwrap().into_text().unwrap();
        assert!(event.contains("response.create"));
        ws.send(Message::Text(
            json!({"type":"response.done"}).to_string().into(),
        ))
        .await
        .unwrap();
        ws.close(None).await.unwrap();
        assert!(matches!(ws.next().await, Some(Ok(Message::Close(_)))));
    });
    let mut session = api
        .connect(SocketApi::Realtime("demo"), Some("user-1"))
        .await
        .unwrap();
    session
        .send(&json!({"type":"response.create"}))
        .await
        .unwrap();
    assert_eq!(
        session.receive().await.unwrap().unwrap()["type"],
        "response.done"
    );
    assert!(session.receive().await.unwrap().is_none());
    server.await.unwrap();
}

#[tokio::test]
async fn rejected_requests_keep_diagnostics_without_echoing_private_data() {
    let (url, log) = spawn_mock_server(|_| MockResp {
        status: 401,
        headers: vec![
            ("x-request-id".into(), "req_123".into()),
            ("Set-Cookie".into(), "session=private-cookie".into()),
        ],
        body: br#"{"error":{"code":"invalid_key","message":"private-message"}}"#.to_vec(),
    });
    let api = OpenAi::new(&format!("{url}/v1"), "test").unwrap();
    let http = api.images(&json!({})).await.unwrap_err();
    assert!(http.to_string().contains("invalid_key"));
    let live = api.connect(SocketApi::Live, None).await.err().unwrap();
    let responses = api.connect(SocketApi::Responses, None).await.err().unwrap();
    for error in [http, live, responses] {
        assert!(error.to_string().contains("401"));
        assert!(error.to_string().contains("req_123"));
        assert!(!format!("{error:?}").contains("private-"));
    }
    let log = log.lock().unwrap();
    assert_eq!(log.len(), 3);
    assert_eq!(log[0].target, "/v1/images/generations");
    assert_eq!(log[1].target, "/v1/live/sessions");
    assert_eq!(log[2].target, "/v1/responses");
}
