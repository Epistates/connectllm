//! The `connectllm` command-line tool.
//!
//! `connectllm serve` runs the `connectllm-gateway` HTTP gateway from a TOML config. The other
//! subcommands generate virtual keys (`keygen`), show and sign model catalogs (`catalog`),
//! list local runtime models (`models`), inspect VCR cassettes (`vcr`), summarize and verify
//! the audit ledger (`ledger`), and run offline self-checks (`conformance`). Run
//! `connectllm --help` for the flags. This crate is a binary only and has no library API.

#![forbid(unsafe_code)]

mod provider;
use aws_lc_rs::rand::{SecureRandom, SystemRandom};
use clap::{Parser, Subcommand, ValueEnum};
use connectllm_core::{CallContext, ModelLifecycle};
use connectllm_engine::auth::NoAuthSigner;
use connectllm_engine::catalog::{
    Catalog, SignedCatalogEnvelope, generate_ed25519_keypair_pkcs8, parse_models_dev_catalog,
    sign_catalog, verify_catalog, verify_catalog_update,
};
use connectllm_engine::ewma::EwmaTracker;
use connectllm_engine::pii::{PiiKind, PiiPolicy, PiiScanner};
use connectllm_engine::protocols::SseParser;
use connectllm_engine::protocols::{
    LlamaCppLifecycle, LmStudioLifecycle, OllamaLifecycle, VllmLifecycle,
};
use connectllm_engine::schema::{normalize_for_gemini, normalize_for_openai_strict};
use connectllm_engine::transport::{HttpTransport, TransportConfig};
use connectllm_engine::vcr::VcrCassette;
use connectllm_engine::{Client, Provider};
use connectllm_gateway::LEDGER_KEY_ENV;
use connectllm_gateway::{
    AuditLedger, GatewayConfig, GatewayState, LedgerError, LedgerKey, OtlpExporter,
    ProviderRegistry, VerifyMode, VirtualKeyConfig, VirtualKeyStore, serve,
};
use serde_json::json;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Parser)]
#[command(
    name = "connectllm",
    version,
    about = "Enterprise-grade local-first LLM substrate & daemon"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Scaffold and validate community providers.
    Provider {
        #[command(subcommand)]
        command: provider::Command,
    },
    /// Start the multi-dialect local daemon / enterprise gateway.
    Serve {
        #[arg(long, default_value = "127.0.0.1:8080")]
        bind: String,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        ledger: Option<PathBuf>,
        #[arg(long)]
        pii_policy: Option<PiiArg>,
        #[arg(long)]
        ollama_url: Option<String>,
        #[arg(long)]
        lmstudio_url: Option<String>,
    },
    /// Inspect built-in catalog or live local runtime models/VRAM/queues.
    #[command(visible_alias = "vram")]
    Models {
        #[arg(long, default_value_t = false)]
        catalog: bool,
        #[arg(long)]
        local_url: Option<String>,
        #[arg(long, value_enum, default_value = "ollama")]
        kind: LocalKind,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        live: bool,
        #[arg(long)]
        endpoint: Option<String>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Generate a cryptographically random gateway virtual key and its SHA-256 config snippet.
    Keygen {
        #[arg(long, default_value = "default")]
        id: String,
    },
    /// Run built-in offline catalog signing, schema, PII and streaming conformance checks.
    Conformance,
    /// Manage and cryptographically verify Ed25519-signed model catalogs.
    Catalog {
        #[command(subcommand)]
        action: CatalogCmd,
    },
    /// Inspect recorded VCR cassettes.
    Vcr {
        #[command(subcommand)]
        action: VcrCmd,
    },
    /// Inspect and verify the append-only SQLite audit & spend ledger.
    Ledger {
        #[command(subcommand)]
        action: LedgerCmd,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum PiiArg {
    Disabled,
    PinToLocalOnly,
    PinToLocalOrZdr,
    Block,
}

impl From<PiiArg> for PiiPolicy {
    fn from(val: PiiArg) -> Self {
        match val {
            PiiArg::Disabled => PiiPolicy::Disabled,
            PiiArg::PinToLocalOnly => PiiPolicy::PinToLocalOnly,
            PiiArg::PinToLocalOrZdr => PiiPolicy::PinToLocalOrZdr,
            PiiArg::Block => PiiPolicy::Block,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum LocalKind {
    Ollama,
    Lmstudio,
    Llamacpp,
    Vllm,
}

#[derive(Subcommand)]
enum CatalogCmd {
    Show,
    Sign {
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        key_out: PathBuf,
        #[arg(long)]
        pub_out: PathBuf,
        #[arg(long, default_value = "connectllm-key-1")]
        key_id: String,
    },
    Verify {
        #[arg(long)]
        file: PathBuf,
        #[arg(long)]
        pub_key: PathBuf,
    },
    /// Convert a downloaded models.dev `api.json` file into a ConnectLLM catalog (or signed envelope).
    ImportModelsDev {
        #[arg(long)]
        file: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        key: Option<PathBuf>,
        #[arg(long, default_value = "connectllm-key-1")]
        key_id: String,
        #[arg(long, default_value_t = false)]
        merge_builtin: bool,
        /// Date the prices were checked (YYYY-MM-DD); defaults to today (UTC).
        #[arg(long)]
        checked_at: Option<String>,
    },
}

#[derive(Subcommand)]
enum VcrCmd {
    List {
        #[arg(long)]
        dir: PathBuf,
    },
    Inspect {
        #[arg(long)]
        file: PathBuf,
    },
}

#[derive(Subcommand)]
enum LedgerCmd {
    /// List verified outstanding estimates as JSON. Live requests can still be settling.
    Pending {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        key_file: Option<PathBuf>,
    },
    Summary {
        #[arg(long)]
        db: PathBuf,
        /// Hex HMAC key file; defaults to `CONNECTLLM_LEDGER_KEY`, then `<db>.key`.
        #[arg(long)]
        key_file: Option<PathBuf>,
    },
    Verify {
        #[arg(long)]
        db: PathBuf,
        /// Hex HMAC key file; defaults to `CONNECTLLM_LEDGER_KEY`, then `<db>.key`.
        #[arg(long)]
        key_file: Option<PathBuf>,
    },
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    if let Err(err) = run(cli).await {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

async fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Commands::Provider { command } => provider::run(command),
        Commands::Serve {
            bind,
            config,
            ledger,
            pii_policy,
            ollama_url,
            lmstudio_url,
        } => {
            let mut cfg = if let Some(path) = config {
                let raw = std::fs::read_to_string(&path)
                    .map_err(|e| format!("failed reading config `{}`: {e}", path.display()))?;
                toml::from_str::<GatewayConfig>(&raw)
                    .map_err(|e| format!("invalid gateway TOML config: {e}"))?
            } else {
                GatewayConfig::default()
            };

            let bind_str = if bind != "127.0.0.1:8080" || cfg.bind.is_empty() {
                bind
            } else {
                cfg.bind.clone()
            };
            let addr: SocketAddr = bind_str
                .parse()
                .map_err(|e| format!("invalid bind address `{bind_str}`: {e}"))?;
            if cfg.virtual_keys.is_empty() && !addr.ip().is_loopback() {
                return Err(format!(
                    "refusing to serve on non-loopback address `{addr}` without virtual keys; \
                     configure [[virtual_keys]] or bind to 127.0.0.1 / [::1]"
                ));
            }

            if let Some(p) = pii_policy {
                cfg.pii_policy = match p {
                    PiiArg::Disabled => "disabled",
                    PiiArg::PinToLocalOnly => "pin_to_local_only",
                    PiiArg::PinToLocalOrZdr => "pin_to_local_or_zdr",
                    PiiArg::Block => "block",
                }
                .into();
            }
            for (id, protocol, url) in [
                ("ollama", "ollama_native", ollama_url),
                ("lmstudio", "lmstudio_native", lmstudio_url),
            ] {
                if let Some(base_url) = url {
                    let mut ep = connectllm_gateway::EndpointConfig::default();
                    ep.id = id.into();
                    ep.protocol = protocol.into();
                    ep.base_url = base_url;
                    cfg.endpoints.push(ep);
                }
            }
            cfg.validate()?;
            let effective_pii = match cfg.pii_policy.as_str() {
                "disabled" => PiiPolicy::Disabled,
                "pin_to_local_only" => PiiPolicy::PinToLocalOnly,
                "block" => PiiPolicy::Block,
                "pin_to_local_or_zdr" => PiiPolicy::PinToLocalOrZdr,
                _ => return Err("unknown pii_policy".into()),
            };

            let transport = cfg.transport_config()?;
            let mut builder = Client::builder()
                .with_transport_config(transport.clone())
                .with_cache_policy(cfg.cache.prompt)
                .with_cache_affinity(cfg.cache.affinity == connectllm_gateway::Affinity::Auto)
                .with_pii_policy(effective_pii);
            if let Some(price) = cfg.fallback_pricing.clone() {
                builder = builder.with_interceptor(
                    connectllm_engine::interceptor::BudgetGuardInterceptor::new(None)
                        .with_fallback_price(price),
                );
            }
            let ewma_save_target = if let Some(ewma_path_str) = &cfg.ewma_state_path {
                let path = PathBuf::from(ewma_path_str);
                let ewma = Arc::new(EwmaTracker::default());
                if let Err(err) = ewma.load_from_path(&path).await {
                    eprintln!("warning: ignoring EWMA state, starting empty: {err}");
                }
                builder = builder.with_ewma_tracker(ewma.clone());
                Some((ewma, path))
            } else {
                None
            };
            if let Some(cat_path) = &cfg.catalog_path {
                let pub_path = cfg.catalog_pubkey_path.as_ref().ok_or_else(|| {
                    "gateway config `catalog_path` requires `catalog_pubkey_path` for Ed25519 verification"
                        .to_string()
                })?;
                let raw_env = std::fs::read(cat_path)
                    .map_err(|e| format!("failed reading catalog `{cat_path}`: {e}"))?;
                let env: SignedCatalogEnvelope = serde_json::from_slice(&raw_env)
                    .map_err(|e| format!("invalid signed catalog envelope: {e}"))?;
                let pk = std::fs::read(pub_path)
                    .map_err(|e| format!("failed reading catalog pubkey `{pub_path}`: {e}"))?;
                // Refuse a validly signed snapshot older than the built-in catalog.
                let verified = verify_catalog_update(&env, &pk, &Catalog::builtin())
                    .map_err(|e| e.to_string())?;
                builder = builder.with_catalog(Arc::new(Catalog::from_snapshot(verified)));
            }
            builder = ProviderRegistry::with_builtins()
                .apply_endpoints(&cfg.endpoints, builder)
                .map_err(|e| e.to_string())?;

            let ledger_path = ledger.unwrap_or_else(|| PathBuf::from(&cfg.ledger_path));
            let ledger_key = LedgerKey::resolve(
                &ledger_path,
                cfg.ledger_key_path.as_deref().map(std::path::Path::new),
            )
            .map_err(|e| e.to_string())?;
            let audit = AuditLedger::open(&ledger_path, ledger_key).map_err(|e| e.to_string())?;
            audit.verify_hash_chain().await.map_err(|e| e.to_string())?;
            let limits = cfg.server_limits();
            let keys = VirtualKeyStore::new(cfg.virtual_keys);
            let mut state =
                GatewayState::new(builder.try_build().map_err(|e| e.to_string())?, keys, audit);
            state.describe_endpoints(&cfg.endpoints);
            state.default_endpoint = cfg.default_endpoint;
            state.require_auth = cfg.require_auth || !state.keys.is_empty();
            state.pii_policy = effective_pii;
            state.enable_passthrough = cfg.enable_passthrough;
            state.require_native_chat = cfg.require_native_chat;
            #[cfg(feature = "response-cache")]
            {
                state.configure_response_cache(cfg.cache.responses)?;
                state.enable_response_cache = cfg.enable_response_cache;
            }
            state.limits = limits;
            state.metrics_token_sha256 = cfg.metrics_token_sha256;
            state.live_models_min_interval =
                std::time::Duration::from_secs(cfg.live_models_min_interval_secs);
            state.fallback_pricing = cfg.fallback_pricing;
            state.anthropic_beta_allowlist = cfg.anthropic_beta_allowlist;
            if let Some(otlp_url) = &cfg.otlp_endpoint {
                let exporter =
                    OtlpExporter::new(otlp_url, cfg.otlp_allowed_hosts.clone(), transport)?;
                state.otlp = Some(Arc::new(exporter));
            }

            let serve_res = serve(addr, Arc::new(state)).await;
            if let Some((ewma, path)) = ewma_save_target {
                let _ = ewma.save_to_path(&path).await;
            }
            serve_res
        }
        Commands::Keygen { id } => {
            let rng = SystemRandom::new();
            let mut raw = [0u8; 32];
            rng.fill(&mut raw)
                .map_err(|_| "failed generating CSPRNG random bytes".to_string())?;
            let hex: String = raw.iter().map(|b| format!("{b:02x}")).collect();
            let plaintext = format!("vk_{hex}");
            let hash = VirtualKeyConfig::from_plaintext(id.as_str(), &plaintext).key_sha256;
            println!("# Save plaintext key once (never store in config):");
            println!("CONNECTLLM_KEY={plaintext}");
            println!();
            println!("[[virtual_keys]]");
            println!("id = \"{id}\"");
            println!("key_sha256 = \"{hash}\"");
            println!("is_admin = false");
            println!("require_zdr = false");
            println!("require_local = false");
            Ok(())
        }
        Commands::Conformance => run_offline_conformance(),
        Commands::Models {
            catalog,
            local_url,
            kind,
            config,
            live,
            endpoint,
            json,
        } => {
            if config.is_some() || live || endpoint.is_some() {
                let mut builder = Client::builder();
                if let Some(cfg_path) = config {
                    let raw = std::fs::read_to_string(&cfg_path).map_err(|e| {
                        format!("failed reading config `{}`: {e}", cfg_path.display())
                    })?;
                    let cfg = toml::from_str::<GatewayConfig>(&raw)
                        .map_err(|e| format!("invalid config `{}`: {e}", cfg_path.display()))?;
                    cfg.validate()?;
                    builder = ProviderRegistry::with_builtins()
                        .apply_endpoints(&cfg.endpoints, builder)
                        .map_err(|e| e.to_string())?;
                } else {
                    let hosted = [
                        ("openai", "OPENAI_API_KEY", Provider::OPENAI),
                        ("anthropic", "ANTHROPIC_API_KEY", Provider::ANTHROPIC),
                        ("gemini", "GEMINI_API_KEY", Provider::GEMINI),
                        ("groq", "GROQ_API_KEY", Provider::GROQ),
                        ("deepseek", "DEEPSEEK_API_KEY", Provider::DEEPSEEK),
                        ("together", "TOGETHER_API_KEY", Provider::TOGETHER),
                        ("fireworks", "FIREWORKS_API_KEY", Provider::FIREWORKS),
                        ("xai", "XAI_API_KEY", Provider::XAI),
                    ];
                    for (id, var, provider) in hosted {
                        if let Ok(key) = std::env::var(var)
                            && !key.trim().is_empty()
                        {
                            builder = builder
                                .with_provider(id, provider, key)
                                .map_err(|e| e.to_string())?;
                        }
                    }
                    if let Ok(region) = std::env::var("AWS_REGION")
                        && !region.trim().is_empty()
                    {
                        builder = builder
                            .with_bedrock_default("bedrock", region)
                            .map_err(|e| e.to_string())?;
                    }
                    if let Ok(url) = std::env::var("OLLAMA_URL")
                        && !url.trim().is_empty()
                    {
                        builder = builder
                            .with_ollama("ollama", url)
                            .map_err(|e| e.to_string())?;
                    }
                    if let Ok(url) = std::env::var("LMSTUDIO_URL")
                        && !url.trim().is_empty()
                    {
                        builder = builder
                            .with_lmstudio("lmstudio", url)
                            .map_err(|e| e.to_string())?;
                    }
                }
                let client = builder.build();
                let ctx = CallContext::smart(connectllm_core::SmartStrategy::Fastest);
                if let Some(ep) = endpoint {
                    let models = client
                        .list_models(&ctx, &ep)
                        .await
                        .map_err(|e| e.to_string())?;
                    if json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&models).map_err(|e| e.to_string())?
                        );
                    } else {
                        for m in models {
                            println!(
                                "{:<14} {:<36} chat={:<5} ctx={:?} loaded={:?}",
                                ep, m.id, m.supports_chat, m.context_window, m.loaded
                            );
                        }
                    }
                } else {
                    let all = client.list_all_models(&ctx).await;
                    if json {
                        let serializable: std::collections::BTreeMap<String, serde_json::Value> =
                            all.into_iter()
                                .map(|(ep, res)| match res {
                                    Ok(models) => (ep, serde_json::json!({ "ok": models })),
                                    Err(err) => {
                                        (ep, serde_json::json!({ "error": err.to_string() }))
                                    }
                                })
                                .collect();
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&serializable)
                                .map_err(|e| e.to_string())?
                        );
                    } else {
                        for (ep, res) in all {
                            match res {
                                Ok(models) => {
                                    for m in models {
                                        println!(
                                            "{:<14} {:<36} chat={:<5} ctx={:?} loaded={:?}",
                                            ep, m.id, m.supports_chat, m.context_window, m.loaded
                                        );
                                    }
                                }
                                Err(err) => {
                                    eprintln!("[{ep}] discovery error: {err}");
                                }
                            }
                        }
                    }
                }
                return Ok(());
            }

            if catalog || local_url.is_none() {
                let cat = Catalog::builtin();
                let list = cat.all_models();
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&list).map_err(|e| e.to_string())?
                    );
                } else {
                    for entry in list {
                        let price = |micros: Option<u64>| {
                            micros.map_or("unpriced".to_string(), |m| {
                                format!("${:.2}/1M", m as f64 / 1_000_000.0)
                            })
                        };
                        println!(
                            "{:<28} family={:<10} ctx={:<8} in={} out={} local={}",
                            entry.id,
                            entry.provider_family,
                            entry.capabilities.context_window,
                            price(entry.pricing.as_ref().map(|p| p.input_micros_per_1m)),
                            price(entry.pricing.as_ref().map(|p| p.output_micros_per_1m)),
                            entry.capabilities.local
                        );
                    }
                }
                return Ok(());
            }

            let url = local_url.unwrap();
            let transport =
                HttpTransport::new(TransportConfig::default()).map_err(|e| e.to_string())?;
            let signer = Arc::new(NoAuthSigner::localhost());
            let ctx = CallContext::pinned("local", "");
            let instances = match kind {
                LocalKind::Ollama => OllamaLifecycle::new("ollama", url, transport, signer)
                    .list_models(&ctx)
                    .await
                    .map_err(|e| e.to_string())?,
                LocalKind::Lmstudio => LmStudioLifecycle::new("lmstudio", url, transport, signer)
                    .list_models(&ctx)
                    .await
                    .map_err(|e| e.to_string())?,
                LocalKind::Llamacpp => LlamaCppLifecycle::new("llamacpp", url, transport, signer)
                    .list_models(&ctx)
                    .await
                    .map_err(|e| e.to_string())?,
                LocalKind::Vllm => VllmLifecycle::new("vllm", url, transport, signer)
                    .list_models(&ctx)
                    .await
                    .map_err(|e| e.to_string())?,
            };
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&instances).map_err(|e| e.to_string())?
                );
            } else {
                for inst in instances {
                    println!(
                        "{:<30} loaded={:<5} ctx={:?} vram={:?} queue={:?}",
                        inst.id,
                        inst.loaded,
                        inst.active_context_window,
                        inst.vram_used_bytes,
                        inst.queue_depth
                    );
                }
            }
            Ok(())
        }
        Commands::Catalog { action } => match action {
            CatalogCmd::Show => {
                let snap = Catalog::builtin().to_snapshot("2026-12-01T00:00:00Z");
                println!(
                    "{}",
                    serde_json::to_string_pretty(&snap).map_err(|e| e.to_string())?
                );
                Ok(())
            }
            CatalogCmd::Sign {
                out,
                key_out,
                pub_out,
                key_id,
            } => {
                let (pkcs8, pub_bytes) =
                    generate_ed25519_keypair_pkcs8().map_err(|e| e.to_string())?;
                let snap = Catalog::builtin().to_snapshot(jiff::Timestamp::now().to_string());
                let env = sign_catalog(&snap, &pkcs8, key_id).map_err(|e| e.to_string())?;
                write_private_key(&key_out, &pkcs8)?;
                std::fs::write(&pub_out, &pub_bytes).map_err(|e| e.to_string())?;
                let env_json = serde_json::to_string_pretty(&env).map_err(|e| e.to_string())?;
                std::fs::write(&out, env_json).map_err(|e| e.to_string())?;
                println!("signed catalog written to {}", out.display());
                Ok(())
            }
            CatalogCmd::Verify { file, pub_key } => {
                let raw = std::fs::read(&file).map_err(|e| e.to_string())?;
                let env: SignedCatalogEnvelope =
                    serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
                let pk = std::fs::read(&pub_key).map_err(|e| e.to_string())?;
                let verified = verify_catalog(&env, &pk).map_err(|e| e.to_string())?;
                println!(
                    "verified catalog snapshot v{} ({} models)",
                    verified.schema_version,
                    verified.models.len()
                );
                Ok(())
            }
            CatalogCmd::ImportModelsDev {
                file,
                out,
                key,
                key_id,
                merge_builtin,
                checked_at,
            } => {
                let raw = std::fs::read(&file).map_err(|e| {
                    format!("failed reading models.dev JSON `{}`: {e}", file.display())
                })?;
                let checked_at = checked_at.unwrap_or_else(today_utc);
                let parsed =
                    parse_models_dev_catalog(&raw, &checked_at).map_err(|e| e.to_string())?;
                let snapshot = if merge_builtin {
                    let mut cat = Catalog::builtin();
                    cat.merge_snapshot(parsed);
                    cat.to_snapshot(&checked_at)
                } else {
                    parsed
                };
                if let Some(key_path) = key {
                    let pkcs8 = std::fs::read(&key_path).map_err(|e| {
                        format!(
                            "failed reading Ed25519 PKCS#8 key `{}`: {e}",
                            key_path.display()
                        )
                    })?;
                    let env = sign_catalog(&snapshot, &pkcs8, key_id).map_err(|e| e.to_string())?;
                    let json = serde_json::to_string_pretty(&env).map_err(|e| e.to_string())?;
                    std::fs::write(&out, json).map_err(|e| e.to_string())?;
                    println!(
                        "imported {} models into signed catalog {}",
                        snapshot.models.len(),
                        out.display()
                    );
                } else {
                    let json =
                        serde_json::to_string_pretty(&snapshot).map_err(|e| e.to_string())?;
                    std::fs::write(&out, json).map_err(|e| e.to_string())?;
                    println!(
                        "imported {} models into catalog snapshot {}",
                        snapshot.models.len(),
                        out.display()
                    );
                }
                Ok(())
            }
        },
        Commands::Vcr { action } => match action {
            VcrCmd::List { dir } => {
                for entry in std::fs::read_dir(&dir).map_err(|e| e.to_string())? {
                    let entry = entry.map_err(|e| e.to_string())?;
                    println!("{}", entry.path().display());
                }
                Ok(())
            }
            VcrCmd::Inspect { file } => {
                let raw = std::fs::read(&file).map_err(|e| e.to_string())?;
                let cassette: VcrCassette =
                    serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
                match cassette {
                    VcrCassette::Chat {
                        request_hash,
                        response,
                    } => {
                        println!(
                            "chat hash={request_hash} model={} text={:?}",
                            response.meta.resolved_model,
                            response.text()
                        );
                    }
                    VcrCassette::ChatStream {
                        request_hash,
                        events,
                    } => {
                        println!("chat_stream hash={request_hash} events={}", events.len());
                    }
                    _ => println!("cassette of a kind this version does not know"),
                }
                Ok(())
            }
        },
        Commands::Ledger { action } => match action {
            LedgerCmd::Pending { db, key_file } => {
                let ledger = open_ledger(&db, key_file.as_deref())?;
                let holds = ledger.pending_spend().await.map_err(|e| e.to_string())?;
                println!(
                    "{}",
                    serde_json::to_string(&holds).map_err(|e| e.to_string())?
                );
                Ok(())
            }
            LedgerCmd::Summary { db, key_file } => {
                let ledger = open_ledger(&db, key_file.as_deref())?;
                for row in ledger.summary_by_key().await.map_err(|e| e.to_string())? {
                    println!(
                        "key_id={} spent=${:.6}",
                        row.key_id,
                        row.spent_microdollars as f64 / 1_000_000.0
                    );
                }
                Ok(())
            }
            LedgerCmd::Verify { db, key_file } => {
                let ledger = open_ledger(&db, key_file.as_deref())?;
                let status = ledger
                    .verify(VerifyMode::Full)
                    .await
                    .map_err(|e| e.to_string())?;
                println!(
                    "ledger chain verified ({} events, head {})",
                    status.event_count, status.head.entry_hash
                );
                Ok(())
            }
        },
    }
}

/// Opens an existing ledger for inspection. Unlike `serve`, never generates a key: a missing key
/// is an error.
fn open_ledger(
    db: &std::path::Path,
    key_file: Option<&std::path::Path>,
) -> Result<AuditLedger, String> {
    if !db.exists() {
        return Err(format!("ledger `{}` does not exist", db.display()));
    }
    let mut sibling = db.as_os_str().to_os_string();
    sibling.push(".key");
    let sibling = PathBuf::from(sibling);
    let env_set = std::env::var(LEDGER_KEY_ENV).is_ok_and(|v| !v.trim().is_empty());
    if !env_set && key_file.is_none() && !sibling.exists() {
        return Err(format!(
            "no ledger key: set {LEDGER_KEY_ENV}, pass --key-file, or place it at `{}`",
            sibling.display()
        ));
    }
    let key = LedgerKey::resolve(db, key_file).map_err(|e| e.to_string())?;
    match AuditLedger::open(db, key.clone()) {
        // A running gateway holds the write lock; inspect its committed state read-only.
        Err(LedgerError::Locked(_)) => {
            AuditLedger::open_read_only(db, key).map_err(|e| e.to_string())
        }
        other => other.map_err(|e| e.to_string()),
    }
}

/// Writes a private key file readable only by its owner; refuses to overwrite an existing file.
fn write_private_key(path: &std::path::Path, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write as _;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(path)
        .map_err(|e| format!("failed creating private key `{}`: {e}", path.display()))?;
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(|e| format!("failed writing private key `{}`: {e}", path.display()))
}

/// Today's date in UTC as `YYYY-MM-DD`.
fn today_utc() -> String {
    jiff::tz::Offset::UTC
        .to_datetime(jiff::Timestamp::now())
        .date()
        .to_string()
}

fn run_offline_conformance() -> Result<(), String> {
    // 1. Ed25519 Catalog Sign + Verify
    let (pkcs8, pub_bytes) = generate_ed25519_keypair_pkcs8().map_err(|e| e.to_string())?;
    let snap = Catalog::builtin().to_snapshot("2026-12-01T00:00:00Z");
    let env = sign_catalog(&snap, &pkcs8, "conformance-k1").map_err(|e| e.to_string())?;
    let verified = verify_catalog(&env, &pub_bytes).map_err(|e| e.to_string())?;
    if verified.models.len() != snap.models.len() {
        return Err("Ed25519 catalog verification count mismatch".into());
    }
    println!("[PASS] ed25519-signed-catalog");

    // 2. JSON Schema Normalization (OpenAI strict & Gemini subset)
    let raw_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": { "score": { "type": "integer", "default": 5 } }
    });
    let oai = normalize_for_openai_strict(&raw_schema)?;
    if oai["additionalProperties"] != false || oai["required"] != json!(["score"]) {
        return Err("OpenAI strict schema normalization failed".into());
    }
    let gem = normalize_for_gemini(&raw_schema);
    if gem.get("$schema").is_some() || gem["properties"]["score"].get("default").is_some() {
        return Err("Gemini schema normalization failed".into());
    }
    println!("[PASS] schema-normalizer-openai-gemini");

    // 3. PII Scanner
    let mut hits = Vec::new();
    PiiScanner::scan_text(
        "ssn 123-45-6789 key sk-abcdefgh0123456789 email a@b.com",
        &mut hits,
    );
    if !(hits.contains(&PiiKind::Ssn)
        && hits.contains(&PiiKind::ApiKey)
        && hits.contains(&PiiKind::Email))
    {
        return Err("PII scanner missed expected patterns".into());
    }
    println!("[PASS] pii-scanner");

    // 4. UTF-8 multi-byte SSE split
    let mut sse = SseParser::new();
    let payload = "data: {\"text\":\"héllo 🚀\"}\n\n".as_bytes();
    let mut frames = Vec::new();
    for b in payload.chunks(1) {
        frames.extend(
            sse.push_bytes(b)
                .map_err(|err| format!("SSE parser rejected a 1-byte chunk: {err}"))?,
        );
    }
    if frames.len() != 1 || !frames[0].data.contains("héllo 🚀") {
        return Err("UTF-8 1-byte SSE chunking check failed".into());
    }
    println!("[PASS] sse-utf8-chunk-safety");

    println!("All offline conformance checks passed.");
    Ok(())
}
