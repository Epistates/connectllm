use crate::config::EndpointConfig;
use connectllm_core::{AuthSigner, LlmError, TrustedHostPolicy};
use connectllm_engine::auth::{BearerAuthSigner, HeaderAuthSigner, NoAuthSigner};
use connectllm_engine::cloud_auth::{
    AwsSigV4Signer, DefaultAwsCredentials, GcpAdcTokenSource, resolve_aws_region,
};
use connectllm_engine::protocols::{BedrockConverseAdapter, GeminiAdapter, VertexAdapter};
use connectllm_engine::{ClientBuilder, EndpointEntry};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Pluggable gateway endpoint factory invoked by [`ProviderRegistry`] for each `[[endpoints]]`
/// block in TOML configuration. Factories that need an HTTP transport of their own (for
/// credentials, say) take the builder's shared one with [`ClientBuilder::http_transport`].
pub trait EndpointFactory: Send + Sync {
    /// Registers the endpoint described by `ep` on `builder` and returns the builder.
    ///
    /// The registry applies `ep.zdr` and `ep.local` afterwards, so a factory need not. Return
    /// [`LlmError::InvalidRequest`] for a block that is missing required settings.
    fn build(&self, ep: &EndpointConfig, builder: ClientBuilder)
    -> Result<ClientBuilder, LlmError>;
}

/// Registry mapping protocol names (such as `"bedrock_converse"`, `"open_responses"`, or custom
/// third-party protocols) to [`EndpointFactory`] builders.
#[derive(Clone, Default)]
pub struct ProviderRegistry {
    factories: BTreeMap<String, Arc<dyn EndpointFactory>>,
}

struct PluginFactory<P>(P);
impl<P: connectllm_engine::ProviderPlugin> EndpointFactory for PluginFactory<P> {
    fn build(
        &self,
        ep: &EndpointConfig,
        builder: ClientBuilder,
    ) -> Result<ClientBuilder, LlmError> {
        if !ep.extra.is_empty()
            || !ep.base_url.is_empty()
            || ep.auth_env.is_some()
            || ep.auth_header.is_some()
            || !ep.allowed_hosts.is_empty()
        {
            return Err(LlmError::invalid_request(
                "preconfigured plugins own their URL and auth. Use EndpointFactory for deployment-specific settings",
            ));
        }
        builder.with_plugin(&ep.id, &self.0)
    }
}

impl ProviderRegistry {
    /// Reuse a preconfigured SDK plugin as a protocol. Refuse to replace an existing factory.
    pub fn with_plugin<P: connectllm_engine::ProviderPlugin + 'static>(
        mut self,
        plugin: P,
    ) -> Result<Self, LlmError> {
        let name = plugin.name().to_owned();
        if name.trim().is_empty() || self.has_protocol(&name) {
            return Err(LlmError::invalid_request(format!(
                "duplicate or empty plugin name `{name}`"
            )));
        }
        self.register(name, Arc::new(PluginFactory(plugin)));
        Ok(self)
    }

    /// Protocols available in this build, in stable lexical order.
    pub fn protocols(&self) -> impl Iterator<Item = &str> {
        self.factories.keys().map(String::as_str)
    }

    /// An empty registry with no protocols.
    pub fn new() -> Self {
        Self::default()
    }

    /// A registry with every built-in protocol: `open_responses`, `openai_chat`,
    /// `anthropic_messages`, `gemini_generate`, `gemini_interactions` and `vllm_native` (signed
    /// with [`signer_for_endpoint`]); `ollama_native`, `lmstudio_native` and `llamacpp_native`
    /// (no auth, loopback only unless `allowed_hosts` is set); `bedrock_converse`,
    /// `bedrock_invoke`, `azure_openai`, `rerank` and `vertex_generate`.
    ///
    /// `bedrock_invoke` is the same endpoint with Claude chat sent through InvokeModel (see
    /// [`BedrockInvokeAdapter`](connectllm_engine::protocols::BedrockInvokeAdapter)); it takes
    /// the same options. `bedrock_converse` uses `auth_env` when set, then a Bedrock API key
    /// from the environment unless the block asks for AWS credentials (`aws_profile`,
    /// `aws_use_imds` or `aws_allow_credential_process`), and otherwise SigV4 with the default
    /// AWS credential chain. `vertex_generate` uses GCP Application Default Credentials.
    pub fn with_builtins() -> Self {
        let mut reg = Self::new();
        let signed: [(&str, SignedPreset); 5] = [
            ("open_responses", |b, id, url, signer| {
                b.with_openai_responses(id, url, signer)
            }),
            ("openai_chat", |b, id, url, signer| {
                b.with_openai_chat(id, url, signer)
            }),
            ("anthropic_messages", |b, id, url, signer| {
                b.with_anthropic(id, url, signer)
            }),
            ("gemini_interactions", |b, id, url, signer| {
                b.with_gemini_interactions(id, url, signer)
            }),
            ("vllm_native", |b, id, url, signer| {
                b.with_vllm(id, url, signer)
            }),
        ];
        for (protocol, preset) in signed {
            reg.register(protocol, Arc::new(SignedFactory(preset)));
        }
        let local: [(&str, LocalPreset); 3] = [
            ("ollama_native", |b, id, url, policy| {
                b.with_ollama_trusted(id, url, policy)
            }),
            ("lmstudio_native", |b, id, url, policy| {
                b.with_lmstudio_trusted(id, url, policy)
            }),
            ("llamacpp_native", |b, id, url, policy| {
                b.with_llamacpp_trusted(id, url, policy)
            }),
        ];
        for (protocol, preset) in local {
            reg.register(protocol, Arc::new(LocalRuntimeFactory(preset)));
        }
        reg.register(
            "bedrock_converse",
            Arc::new(BedrockFactory { invoke: false }),
        );
        reg.register("bedrock_invoke", Arc::new(BedrockFactory { invoke: true }));
        reg.register("azure_openai", Arc::new(AzureOpenAiFactory));
        reg.register("rerank", Arc::new(RerankFactory));
        reg.register("vertex_generate", Arc::new(VertexFactory));
        reg.register("gemini_generate", Arc::new(GeminiFactory));
        reg
    }

    /// Registers `factory` under `protocol`, replacing any factory already registered there
    /// (including a built-in).
    pub fn register(&mut self, protocol: impl Into<String>, factory: Arc<dyn EndpointFactory>) {
        self.factories.insert(protocol.into(), factory);
    }

    /// True when a factory is registered under `protocol`.
    pub fn has_protocol(&self, protocol: &str) -> bool {
        self.factories.contains_key(protocol)
    }

    /// Registers each endpoint on `builder` with its protocol's factory, in order, and applies
    /// the endpoint's `zdr` and `local` flags.
    ///
    /// Fails with [`LlmError::InvalidRequest`] on the first block whose protocol has no factory,
    /// and passes on any error a factory returns.
    pub fn apply_endpoints(
        &self,
        endpoints: &[EndpointConfig],
        mut builder: ClientBuilder,
    ) -> Result<ClientBuilder, LlmError> {
        let mut ids = std::collections::HashSet::new();
        for ep in endpoints {
            if ep.id.trim().is_empty() || !ids.insert(&ep.id) {
                return Err(LlmError::invalid_request("duplicate or empty endpoint ID"));
            }
            let factory = self.factories.get(&ep.protocol).ok_or_else(|| {
                LlmError::invalid_request(format!(
                    "unsupported endpoint protocol `{}`",
                    ep.protocol
                ))
            })?;
            builder = factory
                .build(ep, builder)?
                .set_endpoint_flags(&ep.id, ep.zdr, ep.local.then_some(true))?
                .set_endpoint_billing(&ep.id, ep.billable)?;
            if !ep.models.is_empty() {
                let models = ep
                    .models
                    .iter()
                    .map(|(id, m)| m.entry(id, &ep.id))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(LlmError::invalid_request)?;
                builder = builder.with_endpoint_models(&ep.id, models)?;
            }
            if let Some(mode) = ep.prompt_cache {
                builder = builder.set_prompt_cache(&ep.id, mode)?;
            }
        }
        Ok(builder)
    }
}

/// Builds the [`AuthSigner`] for an [`EndpointConfig`], with its [`TrustedHostPolicy`].
///
/// The policy is `allowed_hosts` when set, otherwise the base URL's host and port (loopback
/// only when the base URL does not parse). The signer sends the key from the `auth_env`
/// variable in `auth_header`, or as a bearer token when no header is named; without
/// `auth_env` it sends no credentials but still enforces the policy. Fails with
/// [`LlmError::AuthExpired`] when the `auth_env` variable is unset or blank, and with
/// [`LlmError::InvalidRequest`] when `auth_header` is not a valid header name.
pub fn signer_for_endpoint(ep: &EndpointConfig) -> Result<Arc<dyn AuthSigner>, LlmError> {
    let derived = TrustedHostPolicy::for_base_url(&ep.base_url)
        .unwrap_or_else(|_| TrustedHostPolicy::localhost_only());
    let policy = host_policy_for_endpoint(ep, derived);
    Ok(match env_signer(ep, policy.clone())? {
        Some(signer) => signer,
        None => Arc::new(NoAuthSigner::with_policy(policy)),
    })
}

/// The key named by `auth_env`, sent in `auth_header` or as a bearer token; `None` without
/// `auth_env`.
fn env_signer(
    ep: &EndpointConfig,
    policy: TrustedHostPolicy,
) -> Result<Option<Arc<dyn AuthSigner>>, LlmError> {
    Ok(match (&ep.auth_env, &ep.auth_header) {
        (Some(var), Some(hdr)) => Some(Arc::new(HeaderAuthSigner::from_env(hdr, var, policy)?)),
        (Some(var), None) => Some(Arc::new(BearerAuthSigner::from_env(var, policy)?)),
        (None, _) => None,
    })
}

/// The endpoint's `allowed_hosts` when it sets them, otherwise `derived`.
fn host_policy_for_endpoint(ep: &EndpointConfig, derived: TrustedHostPolicy) -> TrustedHostPolicy {
    if ep.allowed_hosts.is_empty() {
        derived
    } else {
        TrustedHostPolicy::https_hosts(ep.allowed_hosts.clone())
    }
}

type SignedPreset =
    fn(ClientBuilder, &str, &str, Arc<dyn AuthSigner>) -> Result<ClientBuilder, LlmError>;

/// A protocol registered with the endpoint's base URL and [`signer_for_endpoint`].
struct SignedFactory(SignedPreset);
impl EndpointFactory for SignedFactory {
    fn build(
        &self,
        ep: &EndpointConfig,
        builder: ClientBuilder,
    ) -> Result<ClientBuilder, LlmError> {
        (self.0)(builder, &ep.id, &ep.base_url, signer_for_endpoint(ep)?)
    }
}

type LocalPreset =
    fn(ClientBuilder, &str, &str, TrustedHostPolicy) -> Result<ClientBuilder, LlmError>;

/// A local runtime without auth, reachable on loopback unless the endpoint sets
/// `allowed_hosts`.
struct LocalRuntimeFactory(LocalPreset);
impl EndpointFactory for LocalRuntimeFactory {
    fn build(
        &self,
        ep: &EndpointConfig,
        builder: ClientBuilder,
    ) -> Result<ClientBuilder, LlmError> {
        let policy = host_policy_for_endpoint(ep, TrustedHostPolicy::localhost_only());
        (self.0)(builder, &ep.id, &ep.base_url, policy)
    }
}

/// `azure_openai`: the v1 API (Responses, or Chat Completions with
/// `chat_api = "chat_completions"`) unless `api_version` selects the legacy deployments API.
struct AzureOpenAiFactory;
impl EndpointFactory for AzureOpenAiFactory {
    fn build(
        &self,
        ep: &EndpointConfig,
        builder: ClientBuilder,
    ) -> Result<ClientBuilder, LlmError> {
        let invalid = |what: &str| {
            LlmError::invalid_request(format!("azure_openai endpoint `{}` {what}", ep.id))
        };
        let chat_completions = match ep.chat_api.as_deref() {
            None | Some("responses") => false,
            Some("chat_completions") => true,
            Some(other) => {
                return Err(invalid(&format!(
                    "has unknown chat_api `{other}` (expected `responses` or `chat_completions`)"
                )));
            }
        };
        let signer = signer_for_endpoint(ep)?;
        let Some(api_version) = ep.api_version.clone() else {
            let deployment = ep.deployment.clone();
            return if chat_completions {
                builder.with_azure_openai_v1_chat(&ep.id, &ep.base_url, deployment, signer)
            } else {
                builder.with_azure_openai_v1(&ep.id, &ep.base_url, deployment, signer)
            };
        };
        if ep.chat_api.as_deref() == Some("responses") {
            return Err(invalid(
                "sets api_version, whose legacy API serves chat only through chat_completions",
            ));
        }
        let deployment = ep
            .deployment
            .clone()
            .ok_or_else(|| invalid("requires `deployment` with `api_version`"))?;
        builder.with_azure_openai(&ep.id, &ep.base_url, deployment, api_version, signer)
    }
}

struct RerankFactory;
impl EndpointFactory for RerankFactory {
    fn build(
        &self,
        ep: &EndpointConfig,
        builder: ClientBuilder,
    ) -> Result<ClientBuilder, LlmError> {
        let signer = signer_for_endpoint(ep)?;
        builder.with_rerank(&ep.id, &ep.base_url, ep.rerank_path.clone(), signer)
    }
}

/// `bedrock_converse`, or with `invoke` set `bedrock_invoke`.
struct BedrockFactory {
    invoke: bool,
}
impl EndpointFactory for BedrockFactory {
    fn build(
        &self,
        ep: &EndpointConfig,
        mut builder: ClientBuilder,
    ) -> Result<ClientBuilder, LlmError> {
        let region = ep
            .region
            .clone()
            .or_else(|| resolve_aws_region(ep.aws_profile.as_deref(), None))
            .unwrap_or_else(|| "us-east-1".into());
        let [runtime_url, control_url, agent_runtime_url] =
            BedrockConverseAdapter::default_hosts(&region).map(|host| format!("https://{host}"));
        let runtime_url = if ep.base_url.trim().is_empty() {
            runtime_url
        } else {
            ep.base_url.clone()
        };
        let control_url = ep.control_base_url.clone().unwrap_or(control_url);
        let agent_runtime_url = ep
            .agent_runtime_base_url
            .clone()
            .unwrap_or(agent_runtime_url);
        let derived = TrustedHostPolicy::for_base_urls(
            [&runtime_url, &control_url, &agent_runtime_url].map(String::as_str),
        )?;
        let policy = host_policy_for_endpoint(ep, derived);

        let uses_aws_credentials =
            ep.aws_profile.is_some() || ep.aws_use_imds || ep.aws_allow_credential_process;
        let signer: Arc<dyn AuthSigner> = match env_signer(ep, policy.clone())? {
            Some(signer) => signer,
            None => match BedrockConverseAdapter::api_key_from_env() {
                Some(api_key) if !uses_aws_credentials => {
                    Arc::new(BearerAuthSigner::new(api_key, policy))
                }
                _ => {
                    let mut creds = DefaultAwsCredentials::new()
                        .with_region(region.clone())
                        .with_transport(builder.http_transport()?);
                    if let Some(profile) = &ep.aws_profile {
                        creds = creds.with_profile(profile);
                    }
                    if ep.aws_use_imds {
                        creds = creds.with_imds(true);
                    }
                    if ep.aws_allow_credential_process {
                        creds = creds.with_credential_process(true);
                    }
                    Arc::new(AwsSigV4Signer::new(
                        region.clone(),
                        "bedrock",
                        Arc::new(creds),
                        policy,
                    ))
                }
            },
        };

        if self.invoke {
            return builder.with_bedrock_invoke_custom(
                &ep.id,
                region,
                runtime_url,
                control_url,
                agent_runtime_url,
                signer,
                ep.role_arn.clone(),
                None,
            );
        }
        builder.with_bedrock_custom(
            &ep.id,
            region,
            runtime_url,
            control_url,
            agent_runtime_url,
            signer,
            ep.role_arn.clone(),
            None,
        )
    }
}

/// `gemini_generate`: the Gemini API with the endpoint's continuation settings.
struct GeminiFactory;
impl EndpointFactory for GeminiFactory {
    fn build(
        &self,
        ep: &EndpointConfig,
        mut builder: ClientBuilder,
    ) -> Result<ClientBuilder, LlmError> {
        let mut adapter = GeminiAdapter::new(
            ep.id.clone(),
            ep.base_url.clone(),
            builder.http_transport()?,
            signer_for_endpoint(ep)?,
        );
        if let Some(on) = ep.gemini_stream_resume {
            adapter = adapter.with_stream_resume(on);
        }
        if let Some(max) = ep.gemini_max_continuations {
            adapter = adapter.with_max_continuations(max);
        }
        Ok(builder.register_endpoint(EndpointEntry::gemini(ep.id.clone(), Arc::new(adapter))))
    }
}

struct VertexFactory;
impl EndpointFactory for VertexFactory {
    fn build(
        &self,
        ep: &EndpointConfig,
        mut builder: ClientBuilder,
    ) -> Result<ClientBuilder, LlmError> {
        let project = ep.project.clone().ok_or_else(|| {
            LlmError::invalid_request(format!(
                "vertex_generate endpoint `{}` requires `project`",
                ep.id
            ))
        })?;
        let location = ep.location.clone().unwrap_or_else(|| "us-central1".into());
        let default_root = VertexAdapter::default_api_root(&location);
        let custom_root = Some(ep.base_url.as_str()).filter(|url| !url.trim().is_empty());
        let derived = TrustedHostPolicy::for_base_urls(
            [default_root.as_str()].into_iter().chain(custom_root),
        )?;
        let policy = host_policy_for_endpoint(ep, derived);
        let transport = builder.http_transport()?;
        let mut token_source = GcpAdcTokenSource::new(transport.clone());
        if ep.gcp_use_metadata {
            token_source = token_source.with_gce_metadata();
        }
        let signer = Arc::new(token_source.into_signer(policy));

        let mut adapter = VertexAdapter::new(ep.id.clone(), project, location, transport, signer);
        if let Some(root) = custom_root {
            adapter = adapter.with_base_url(root);
        }
        if !ep.vertex_publishers.is_empty() {
            adapter = adapter.with_vertex_publishers(ep.vertex_publishers.clone());
        }
        if let Some(on) = ep.gemini_stream_resume {
            adapter = adapter.with_stream_resume(on);
        }
        if let Some(max) = ep.gemini_max_continuations {
            adapter = adapter.with_max_continuations(max);
        }
        Ok(builder.register_endpoint(EndpointEntry::vertex(&ep.id, Arc::new(adapter))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use connectllm_core::WireProtocol;

    fn azure(
        deployment: Option<&str>,
        api_version: Option<&str>,
        chat_api: Option<&str>,
    ) -> EndpointConfig {
        EndpointConfig {
            id: "azure".into(),
            protocol: "azure_openai".into(),
            base_url: "https://res.openai.azure.com".into(),
            deployment: deployment.map(Into::into),
            api_version: api_version.map(Into::into),
            chat_api: chat_api.map(Into::into),
            ..Default::default()
        }
    }

    fn protocol_of(ep: EndpointConfig) -> Result<WireProtocol, LlmError> {
        let builder = ProviderRegistry::with_builtins()
            .apply_endpoints(&[ep], connectllm_engine::Client::builder())?;
        Ok(builder.build().endpoints()["azure"].protocol)
    }

    /// No `api_version` means the v1 API, Responses by default; a dated `api_version` keeps
    /// the legacy deployments API that existing configs use.
    #[test]
    fn azure_openai_defaults_to_v1_and_keeps_the_legacy_api_version_form() {
        assert_eq!(
            protocol_of(azure(None, None, None)).unwrap(),
            WireProtocol::OpenResponses
        );
        assert_eq!(
            protocol_of(azure(Some("gpt-6-luna"), None, Some("responses"))).unwrap(),
            WireProtocol::OpenResponses
        );
        assert_eq!(
            protocol_of(azure(None, None, Some("chat_completions"))).unwrap(),
            WireProtocol::OpenAiChat
        );
        assert_eq!(
            protocol_of(azure(Some("gpt-4o"), Some("2024-10-21"), None)).unwrap(),
            WireProtocol::OpenAiChat
        );

        for bad in [
            azure(None, Some("2024-10-21"), None),
            azure(Some("gpt-4o"), Some("2024-10-21"), Some("responses")),
            azure(None, None, Some("completions")),
        ] {
            assert!(
                matches!(
                    protocol_of(bad.clone()),
                    Err(LlmError::InvalidRequest { .. })
                ),
                "{bad:?}"
            );
        }

        let mut misplaced = azure(None, None, Some("chat_completions"));
        misplaced.protocol = "openai_chat".into();
        assert!(misplaced.validate_builtin().is_err());
    }

    /// `gemini_interactions` is a built-in protocol of its own, next to `gemini_generate`.
    #[test]
    fn gemini_interactions_is_a_builtin_protocol() {
        let ep = EndpointConfig {
            id: "gemini".into(),
            protocol: "gemini_interactions".into(),
            base_url: "https://generativelanguage.googleapis.com/v1".into(),
            ..Default::default()
        };
        let builder = ProviderRegistry::with_builtins()
            .apply_endpoints(&[ep], connectllm_engine::Client::builder())
            .unwrap();
        assert_eq!(
            builder.build().endpoints()["gemini"].protocol,
            WireProtocol::GeminiInteractions
        );
    }
}
