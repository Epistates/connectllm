//! Local provider scaffolding. Validation never loads third-party code.
use clap::Subcommand;
use connectllm_gateway::{GatewayConfig, ProviderRegistry};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Subcommand)]
pub(crate) enum Command {
    /// List protocol names available to this gateway build.
    List,
    /// Create a standalone Rust plugin, manifest and offline contract tests.
    Init {
        name: String,
        /// Use path dependencies from this ConnectLLM source checkout.
        #[arg(long)]
        workspace: Option<PathBuf>,
    },
    /// Validate a manifest or generated project directory offline.
    Check {
        path: PathBuf,
        /// Also run cargo test in a trusted local project. Executes project code.
        #[arg(long)]
        test: bool,
    },
}

pub(crate) fn run(command: Command) -> Result<(), String> {
    match command {
        Command::List => {
            for name in ProviderRegistry::with_builtins().protocols() {
                println!("{name}")
            }
            Ok(())
        }
        Command::Init { name, workspace } => init(&name, workspace.as_deref()),
        Command::Check { path, test } => {
            let path = if path.exists() {
                path
            } else {
                PathBuf::from(format!("connectllm-provider-{}", path.display()))
            };
            let file = if path.is_dir() {
                path.join("provider.toml")
            } else {
                path
            };
            let raw = fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
            let config: GatewayConfig = toml::from_str(&raw)
                .map_err(|e| {
                    let prefix = e.span().and_then(|s| raw.get(..s.start)).unwrap_or("");
                    let line = prefix.matches('\n').count() + 1;
                    let column = prefix.rsplit('\n').next().unwrap_or("").chars().count() + 1;
                    format!("{}:{line}:{column}: invalid provider TOML. Check spelling, types and required fields",file.display())
                })?;
            config.validate()?;
            config.transport_config()?;
            if config.endpoints.is_empty() {
                return Err("no [[endpoints]] declarations".into());
            }
            let registry = ProviderRegistry::with_builtins();
            for ep in config.endpoints {
                if !registry.has_protocol(&ep.protocol) {
                    return Err(format!(
                        "unknown protocol `{}`, see provider list",
                        ep.protocol
                    ));
                }
                if ep.base_url.is_empty() {
                    if !matches!(
                        ep.protocol.as_str(),
                        "bedrock_invoke" | "bedrock_converse" | "vertex_generate"
                    ) {
                        return Err(format!("missing base_url for {}", ep.id));
                    }
                } else {
                    connectllm_core::TrustedHostPolicy::for_base_url(&ep.base_url)
                        .and_then(|policy| policy.validate_url(&ep.base_url))
                        .map_err(|_| format!("invalid base_url for {}", ep.id))?;
                }
                println!(
                    "{} ({}) · {} declared models",
                    ep.id,
                    ep.protocol,
                    ep.models.len()
                );
            }
            if test {
                let project = file.parent().unwrap_or(Path::new("."));
                let manifest = project.join("Cargo.toml");
                if !manifest.is_file() {
                    return Err("no adjacent Cargo.toml".into());
                }
                let status = std::process::Command::new("cargo")
                    .arg("test")
                    .arg("--manifest-path")
                    .arg(manifest)
                    .status()
                    .map_err(|e| e.to_string())?;
                if !status.success() {
                    return Err("provider tests failed".into());
                }
            }
            Ok(())
        }
    }
}

fn init(name: &str, workspace: Option<&Path>) -> Result<(), String> {
    if name.is_empty()
        || name.len() > 48
        || !name.as_bytes()[0].is_ascii_lowercase()
        || !name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    {
        return Err("use a lowercase provider name starting with a letter, up to 48 letters, digits or hyphens".into());
    }
    let dir = PathBuf::from(format!("connectllm-provider-{name}"));
    let version = env!("CARGO_PKG_VERSION");
    let dependency = |id: &str| -> Result<String, String> {
        if let Some(root) = workspace {
            let path = root
                .join("crates")
                .join(id)
                .canonicalize()
                .map_err(|e| format!("cannot locate {id}: {e}"))?;
            Ok(format!(
                "{{ path = {} }}",
                toml::Value::String(path.display().to_string())
            ))
        } else {
            Ok(format!("\"={version}\""))
        }
    };
    let cargo = format!(
        r#"[package]
name = "connectllm-provider-{name}"
version = "0.1.0"
edition = "2024"
publish = false

[workspace]

[dependencies]
connectllm-provider-kit = {}

[dev-dependencies]
connectllm-conformance = {}
serde_json = "1"
tokio = {{ version = "1", features = ["macros", "rt"] }}
"#,
        dependency("connectllm-provider-kit")?,
        dependency("connectllm-conformance")?
    );
    fs::create_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for sub in ["src", "fixtures", "tests"] {
        fs::create_dir(dir.join(sub)).map_err(|e| e.to_string())?
    }
    for (file, source) in [
        ("Cargo.toml", cargo.as_str()),
        ("src/lib.rs", include_str!("templates/provider.rs.txt")),
        (
            "tests/conformance.rs",
            include_str!("templates/conformance.rs.txt"),
        ),
        ("fixtures/chat.json", include_str!("templates/chat.json")),
        ("fixtures/stream.sse", include_str!("templates/stream.sse")),
        ("fixtures/tool.sse", include_str!("templates/tool.sse")),
        ("provider.toml", include_str!("templates/manifest.txt")),
        (".gitignore", "/target/\n.connectllm/\n"),
        (
            "README.md",
            "# __NAME__ provider\n\nRun `cargo test` here. The fixture server uses loopback. Replace sample model IDs, rates and the base URL in provider.toml before deploying. The stock CLI uses the compatible protocol. Register Plugin in an embedded client or gateway for Rust customizations.\n",
        ),
    ] {
        let contents = if file == "Cargo.toml" {
            source.to_owned()
        } else {
            source
                .replace("__NAME__", name)
                .replace("__IDENT__", &name.replace('-', "_"))
        };
        fs::write(dir.join(file), contents).map_err(|e| e.to_string())?;
    }
    println!(
        "Created {}. Run connectllm provider check {} --test",
        dir.display(),
        dir.display()
    );
    Ok(())
}
