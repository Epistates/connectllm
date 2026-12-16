//! Context windows the client learns from providers: recorded only downwards, kept across
//! rediscovery, and applied wherever the client reports a window.

use connectllm_core::{
    BoxFuture, BoxStream, CallContext, ChatModel, ChatRequest, ChatResponse, DiscoveredModel,
    ErrorProvenance, LlmError, Message, ModelCapabilities, ModelDiscovery, StreamEvent,
    WireProtocol,
};
use connectllm_engine::{Client, EndpointEntry};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

const MODEL: &str = "gpt-5.4-mini";

/// A chat endpoint that refuses every request as too long, naming `limit`.
struct Refuses {
    limit: AtomicU64,
    endpoint: Option<&'static str>,
}

impl ChatModel for Refuses {
    fn capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
        Some({
            let mut caps = ModelCapabilities::default();
            caps.context_window = 400_000;
            caps
        })
    }

    fn chat<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: ChatRequest,
    ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
        Box::pin(async move { Err(self.overflow()) })
    }

    fn chat_stream<'a>(
        &'a self,
        _ctx: &'a CallContext,
        _req: ChatRequest,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>> {
        Box::pin(async move { Err(self.overflow()) })
    }
}

impl Refuses {
    fn overflow(&self) -> LlmError {
        let limit = self.limit.load(Ordering::SeqCst);
        let mut provenance = ErrorProvenance::default();
        provenance.model = Some(MODEL.into());
        provenance.endpoint = self.endpoint.map(str::to_string);
        LlmError::ContextOverflow {
            message: "too long".into(),
            limit: (limit > 0).then_some(limit),
            requested: Some(500_000),
            provenance: Box::new(provenance),
        }
    }
}

/// A listing that always reports a window of 1,000,000 for the model.
struct Lists;

impl ModelDiscovery for Lists {
    fn list_models<'a>(
        &'a self,
        _ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Vec<DiscoveredModel>, LlmError>> {
        Box::pin(async {
            Ok(vec![{
                let mut m = DiscoveredModel::default();
                m.id = MODEL.into();
                m.supports_chat = true;
                m.context_window = Some(1_000_000);
                m
            }])
        })
    }
}

fn build_client(refuses: Refuses, learning: bool) -> (Client, Arc<Refuses>) {
    let refuses = Arc::new(refuses);
    let mut ep = EndpointEntry::new("ep", WireProtocol::OpenAiChat);
    ep.chat = Some(refuses.clone());
    ep.discovery = Some(Arc::new(Lists));
    let client = Client::builder()
        .register_endpoint(ep)
        .with_context_window_learning(learning)
        .build();
    (client, refuses)
}

fn refuses(limit: u64) -> Refuses {
    Refuses {
        limit: AtomicU64::new(limit),
        endpoint: Some("ep"),
    }
}

fn ctx() -> CallContext {
    CallContext::pinned("ep", MODEL)
}

fn request() -> ChatRequest {
    ChatRequest::new(MODEL, vec![Message::user("hi")])
}

#[tokio::test]
async fn an_observed_window_only_ever_lowers_the_catalog_window() {
    let (client, _) = build_client(refuses(0), true);
    let catalog = client
        .catalog()
        .resolve(MODEL)
        .unwrap()
        .capabilities
        .context_window;
    assert!(catalog > 100_000);
    assert_eq!(client.context_window("ep", MODEL), Some(catalog));

    assert!(
        !client.observe_context_window("ep", MODEL, catalog),
        "not lower"
    );
    assert!(!client.observe_context_window("ep", MODEL, catalog + 1));
    assert!(
        !client.observe_context_window("ep", MODEL, 100),
        "below the floor"
    );
    assert_eq!(client.observed_context_window("ep", MODEL), None);

    assert!(client.observe_context_window("ep", MODEL, 200_000));
    assert_eq!(client.context_window("ep", MODEL), Some(200_000));
    assert!(
        !client.observe_context_window("ep", MODEL, 250_000),
        "raising is refused"
    );
    assert!(client.observe_context_window("ep", MODEL, 150_000));
    assert_eq!(
        client.observed_context_windows(),
        vec![(
            "ep".into(),
            client.catalog().resolve(MODEL).unwrap().id.clone(),
            150_000
        )]
    );

    assert!(client.clear_observed_context_window("ep", MODEL));
    assert!(!client.clear_observed_context_window("ep", MODEL));
    assert_eq!(client.context_window("ep", MODEL), Some(catalog));
}

#[tokio::test]
async fn an_overflow_with_a_limit_is_learned_and_reported_everywhere() {
    let (client, _) = build_client(refuses(128_000), true);
    let err = client.chat(&ctx(), request()).await.unwrap_err();
    assert!(matches!(err, LlmError::ContextOverflow { .. }));
    assert_eq!(client.observed_context_window("ep", MODEL), Some(128_000));
    assert_eq!(client.context_window("ep", MODEL), Some(128_000));
    assert_eq!(
        client.capabilities("ep", MODEL).unwrap().context_window,
        128_000
    );

    // A listing that reports more is lowered, again and again: it survives rediscovery.
    for _ in 0..2 {
        let models = client.list_models(&ctx(), "ep").await.unwrap();
        assert_eq!(models[0].context_window, Some(128_000));
    }

    // Clearing the observation returns the listing's own window.
    assert_eq!(client.observed_context_window("ep", MODEL), Some(128_000));
    client.clear_observed_context_windows();
    assert_eq!(client.observed_context_window("ep", MODEL), None);
    let models = client.list_models(&ctx(), "ep").await.unwrap();
    assert_eq!(models[0].context_window, Some(1_000_000));
}

#[tokio::test]
async fn a_stream_refused_for_length_is_learned_too() {
    let (client, _) = build_client(refuses(64_000), true);
    let result = client.chat_stream(&ctx(), request()).await;
    assert!(matches!(result, Err(LlmError::ContextOverflow { .. })));
    assert_eq!(client.observed_context_window("ep", MODEL), Some(64_000));
}

#[tokio::test]
async fn an_overflow_without_a_limit_or_with_learning_off_is_not_learned() {
    let (client, _) = build_client(refuses(0), true);
    let _ = client.chat(&ctx(), request()).await;
    assert_eq!(client.observed_context_window("ep", MODEL), None);

    let (client, _) = build_client(refuses(128_000), false);
    let _ = client.chat(&ctx(), request()).await;
    assert_eq!(client.observed_context_window("ep", MODEL), None);
    // Explicit observations still work.
    assert!(client.observe_context_window("ep", MODEL, 128_000));
}

/// An observation on one endpoint leaves the same model's window on another endpoint alone,
/// in every place the client reports a window.
#[tokio::test]
async fn an_observation_on_one_endpoint_leaves_another_endpoints_window_unchanged() {
    let refuses = Arc::new(refuses(0));
    let mut a = EndpointEntry::new("a", WireProtocol::OpenAiChat);
    a.chat = Some(refuses.clone());
    a.discovery = Some(Arc::new(Lists));
    let mut b = EndpointEntry::new("b", WireProtocol::OpenAiChat);
    b.chat = Some(refuses);
    b.discovery = Some(Arc::new(Lists));
    let client = Client::builder()
        .register_endpoint(a)
        .register_endpoint(b)
        .build();
    let catalog = client
        .catalog()
        .resolve(MODEL)
        .unwrap()
        .capabilities
        .context_window;

    assert!(client.observe_context_window("a", MODEL, 8_192));
    assert_eq!(client.context_window("a", MODEL), Some(8_192));
    assert_eq!(client.context_window("b", MODEL), Some(catalog));
    assert_eq!(client.observed_context_window("b", MODEL), None);
    assert_eq!(
        client.capabilities("a", MODEL).unwrap().context_window,
        8_192
    );
    assert_eq!(
        client.capabilities("b", MODEL).unwrap().context_window,
        400_000
    );
    let ctx = CallContext::pinned("a", MODEL);
    assert_eq!(
        client.list_models(&ctx, "a").await.unwrap()[0].context_window,
        Some(8_192)
    );
    assert_eq!(
        client.list_models(&ctx, "b").await.unwrap()[0].context_window,
        Some(1_000_000)
    );
    assert!(!client.clear_observed_context_window("b", MODEL));
    assert_eq!(client.observed_context_windows().len(), 1);
}

/// An overflow that names no endpoint is not learned from.
#[tokio::test]
async fn an_overflow_without_an_endpoint_is_not_learned() {
    let (client, _) = build_client(
        Refuses {
            limit: AtomicU64::new(128_000),
            endpoint: None,
        },
        true,
    );
    let _ = client.chat(&ctx(), request()).await;
    assert!(client.observed_context_windows().is_empty());
}
