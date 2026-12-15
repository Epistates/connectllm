use crate::{BoxFuture, LlmError};

/// The hosts an [`AuthSigner`] may send credentials to, checked on every request before it is
/// signed.
///
/// [`validate_url`](Self::validate_url) accepts a URL only when it has no userinfo (`user@`),
/// no whitespace or control characters, and a host that matches [`allowed_hosts`]. `https` is
/// always accepted for an allowed host. Plain `http` is accepted for a private IP explicitly
/// pinned by [`Self::for_local_runtime`], for a loopback host when
/// [`allow_http_local_only`] is set, or for the cloud metadata addresses when the policy is
/// pinned to them alone ([`gce_metadata_only`](Self::gce_metadata_only),
/// [`aws_imds_only`](Self::aws_imds_only),
/// [`aws_container_creds_only`](Self::aws_container_creds_only)). This keeps a signer from
/// leaking a key to a host an attacker names (SSRF) or over plaintext.
///
/// [`allowed_hosts`]: Self::allowed_hosts
/// [`allow_http_local_only`]: Self::allow_http_local_only
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TrustedHostPolicy {
    /// Host patterns, compared without regard to ASCII case. A pattern is an exact host
    /// (`api.openai.com`, `127.0.0.1`, `[::1]`), or `*.` and a domain, which matches that
    /// domain and any subdomain. Either form may end in `:port` to accept only that port; the
    /// default port of the scheme is used when the URL has none.
    pub allowed_hosts: Vec<String>,
    /// Accept plain `http` for loopback hosts (`127.0.0.1`, `localhost`, `::1`). It never
    /// allows `http` to any other host.
    pub allow_http_local_only: bool,
    // Opt-in for a single operator-configured, unauthenticated LAN runtime; see
    // `for_local_runtime`.
    private_http: Option<(std::net::IpAddr, u16)>,
}

impl TrustedHostPolicy {
    /// A policy accepting `https` to `hosts` (patterns as in
    /// [`allowed_hosts`](Self::allowed_hosts)), and plain `http` to any of them that is
    /// loopback.
    pub fn https_hosts<I, S>(hosts: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            allowed_hosts: hosts.into_iter().map(Into::into).collect(),
            private_http: None,
            allow_http_local_only: true,
        }
    }

    /// A policy for local runtimes: `127.0.0.1`, `localhost` and `::1` on any port, over
    /// `http` or `https`.
    pub fn localhost_only() -> Self {
        Self::https_hosts(LOOPBACK_HOSTS)
    }

    /// The policy for a provider base URL: exactly the URL's host and port (the scheme's default
    /// port when none is written). Plain `http://` is accepted only when that host is loopback.
    pub fn for_base_url(base_url: &str) -> Result<Self, LlmError> {
        let uri: http::Uri = base_url.trim().parse().map_err(|err| {
            LlmError::invalid_request(format!("invalid provider base URL `{base_url}`: {err}"))
        })?;
        let (Some(scheme), Some(host)) = (uri.scheme_str(), uri.host()) else {
            return Err(LlmError::invalid_request(format!(
                "provider base URL `{base_url}` needs a scheme and host"
            )));
        };
        let port = match (uri.port_u16(), scheme.to_ascii_lowercase().as_str()) {
            (Some(port), _) => port,
            (None, "https") => 443,
            (None, "http") => 80,
            (None, other) => {
                return Err(LlmError::invalid_request(format!(
                    "unsupported URL scheme `{other}` in provider base URL `{base_url}`"
                )));
            }
        };
        Ok(Self::https_hosts([format!(
            "{}:{port}",
            host.to_ascii_lowercase()
        )]))
    }

    /// Like [`Self::for_base_url`], allowing plaintext for one exact private LAN
    /// IP and port. Only for explicitly configured runtimes without credentials.
    pub fn for_local_runtime(base_url: &str) -> Result<Self, LlmError> {
        let mut policy = Self::for_base_url(base_url)?;
        let uri = base_url
            .parse::<http::Uri>()
            .map_err(|_| LlmError::invalid_request("invalid local runtime URL"))?;
        if uri.scheme_str() == Some("http")
            && let Some(ip) = uri
                .host()
                .and_then(|h| h.trim_matches(['[', ']']).parse().ok())
            && match ip {
                std::net::IpAddr::V4(addr) => addr.is_private(),
                std::net::IpAddr::V6(addr) => {
                    addr.is_unique_local() && addr.segments()[..2] != [0xfd00, 0xec2]
                }
            }
        {
            policy.private_http = Some((ip, uri.port_u16().unwrap_or(80)));
        }
        policy.validate_url(base_url)?;
        Ok(policy)
    }

    /// [`for_base_url`](Self::for_base_url) for several URLs: every host any of them trusts.
    pub fn for_base_urls<'u>(
        base_urls: impl IntoIterator<Item = &'u str>,
    ) -> Result<Self, LlmError> {
        let mut allowed_hosts: Vec<String> = Vec::new();
        for url in base_urls {
            for host in Self::for_base_url(url)?.allowed_hosts {
                if !allowed_hosts.contains(&host) {
                    allowed_hosts.push(host);
                }
            }
        }
        Ok(Self::https_hosts(allowed_hosts))
    }

    /// A policy for the Google Compute Engine metadata server (`metadata.google.internal`),
    /// which is reached over plain `http`.
    pub fn gce_metadata_only() -> Self {
        Self {
            allowed_hosts: vec!["metadata.google.internal".to_string()],
            private_http: None,
            allow_http_local_only: false,
        }
    }

    /// A policy for the AWS EC2 instance metadata service (`169.254.169.254`), which is reached
    /// over plain `http`.
    pub fn aws_imds_only() -> Self {
        Self {
            allowed_hosts: vec!["169.254.169.254".to_string()],
            private_http: None,
            allow_http_local_only: false,
        }
    }

    /// A policy for the AWS ECS and EKS Pod Identity container credential endpoints
    /// (`169.254.170.2`, `169.254.170.23` and `[fd00:ec2::23]`), which are reached over plain
    /// `http`.
    pub fn aws_container_creds_only() -> Self {
        Self {
            allowed_hosts: AWS_CONTAINER_HOSTS.iter().map(|h| h.to_string()).collect(),
            private_http: None,
            allow_http_local_only: false,
        }
    }

    /// Checks `raw_url` against the policy, returning [`LlmError::InvalidRequest`] naming the
    /// reason when it is refused.
    pub fn validate_url(&self, raw_url: &str) -> Result<(), LlmError> {
        if raw_url.chars().any(|c| c.is_control() || c.is_whitespace()) {
            return Err(LlmError::invalid_request(
                "URL contains invalid whitespace or control characters",
            ));
        }

        let uri: http::Uri = raw_url
            .parse()
            .map_err(|err| LlmError::invalid_request(format!("invalid URL: {err}")))?;

        let scheme = uri
            .scheme_str()
            .ok_or_else(|| LlmError::invalid_request("URL missing scheme"))?;

        let authority = uri
            .authority()
            .ok_or_else(|| LlmError::invalid_request("URL missing authority/host"))?;

        if authority.as_str().contains('@') {
            return Err(LlmError::invalid_request(
                "URL userinfo (`@`) is forbidden by TrustedHostPolicy",
            ));
        }

        let host = uri
            .host()
            .ok_or_else(|| LlmError::invalid_request("URL missing host"))?
            .to_ascii_lowercase();

        let is_loopback = is_loopback_host(&host);
        let is_private_runtime = self.private_http.is_some_and(|(ip, port)| {
            uri.port_u16().unwrap_or(80) == port
                && host.trim_matches(['[', ']']).parse::<std::net::IpAddr>() == Ok(ip)
        });
        let is_pinned_gce_metadata = host == "metadata.google.internal"
            && self.allowed_hosts.len() == 1
            && self.allowed_hosts[0].eq_ignore_ascii_case("metadata.google.internal");
        let is_pinned_aws_imds = host == "169.254.169.254"
            && self.allowed_hosts.len() == 1
            && self.allowed_hosts[0] == "169.254.169.254";
        let is_pinned_aws_container_creds = AWS_CONTAINER_HOSTS.contains(&host.as_str())
            && !self.allowed_hosts.is_empty()
            && self
                .allowed_hosts
                .iter()
                .all(|h| AWS_CONTAINER_HOSTS.contains(&h.as_str()));

        let scheme_lower = scheme.to_ascii_lowercase();
        match scheme_lower.as_str() {
            "https" => {}
            "http"
                if (self.allow_http_local_only && is_loopback)
                    || is_private_runtime
                    || is_pinned_gce_metadata
                    || is_pinned_aws_imds
                    || is_pinned_aws_container_creds => {}
            "http" => {
                return Err(LlmError::invalid_request(format!(
                    "plaintext http:// forbidden for non-loopback host `{host}`"
                )));
            }
            other => {
                return Err(LlmError::invalid_request(format!(
                    "unsupported URL scheme `{other}`"
                )));
            }
        }

        let effective_port =
            uri.port_u16()
                .unwrap_or(if scheme_lower == "https" { 443 } else { 80 });

        let host_allowed = self.allowed_hosts.iter().any(|pattern| {
            let pat = pattern.to_ascii_lowercase();
            let (host_pat, port_pat) = split_host_and_port(&pat);
            if let Some(expected_port) = port_pat
                && effective_port != expected_port
            {
                return false;
            }
            if let Some(suffix) = host_pat.strip_prefix("*.") {
                !suffix.is_empty() && (host == suffix || host.ends_with(&format!(".{suffix}")))
            } else {
                host == host_pat
                    || host.trim_matches(['[', ']']) == host_pat.trim_matches(['[', ']'])
            }
        });

        if !host_allowed {
            return Err(LlmError::invalid_request(format!(
                "host `{host}` rejected by TrustedHostPolicy"
            )));
        }

        Ok(())
    }
}

/// Object-safe authentication signer applied exclusively at the final HTTP transport boundary.
///
/// The transport checks the URL against [`host_policy`](Self::host_policy) before it calls
/// [`sign_request`](Self::sign_request) and again afterwards, so credentials only go to a
/// trusted host.
pub trait AuthSigner: Send + Sync {
    /// The hosts this signer's credentials may be sent to.
    fn host_policy(&self) -> &TrustedHostPolicy;

    /// Whether signing reads or changes payload bytes. Header-only implementations receive
    /// an empty body, allowing the transport to reuse the original bytes on refresh.
    fn signs_body(&self) -> bool {
        true
    }

    /// Mutates `req` headers (or query/signature) immediately prior to transport send.
    /// `refresh` is `true` when retrying after [`LlmError::AuthExpired`].
    fn sign_request<'a>(
        &'a self,
        req: &'a mut http::Request<Vec<u8>>,
        refresh: bool,
    ) -> BoxFuture<'a, Result<(), LlmError>>;
}

const LOOPBACK_HOSTS: [&str; 4] = ["127.0.0.1", "localhost", "::1", "[::1]"];

/// The ECS task and EKS Pod Identity Agent addresses, as URL hosts.
const AWS_CONTAINER_HOSTS: [&str; 3] = ["169.254.170.2", "169.254.170.23", "[fd00:ec2::23]"];

fn is_loopback_host(host: &str) -> bool {
    LOOPBACK_HOSTS.contains(&host)
}

fn split_host_and_port(pattern: &str) -> (&str, Option<u16>) {
    if pattern.starts_with('[')
        && let Some(end) = pattern.find(']')
    {
        let host = &pattern[..=end];
        if let Some(port_str) = pattern[end + 1..].strip_prefix(':')
            && let Ok(port) = port_str.parse::<u16>()
        {
            return (host, Some(port));
        }
        return (host, None);
    }
    if pattern.bytes().filter(|&b| b == b':').count() > 1 {
        return (pattern, None);
    }
    if let Some((h, p)) = pattern.rsplit_once(':')
        && let Ok(port) = p.parse::<u16>()
    {
        return (h, Some(port));
    }
    (pattern, None)
}

#[cfg(test)]
mod tests {
    use super::TrustedHostPolicy;

    #[test]
    fn local_runtime_policy_allows_one_private_ip_and_port_over_http() {
        let p = TrustedHostPolicy::for_local_runtime("http://192.168.1.20:1234").unwrap();
        assert!(p.validate_url("http://192.168.1.20:1234/v1/models").is_ok());
        assert!(
            p.validate_url("http://192.168.1.20:9999/v1/models")
                .is_err()
        );
        assert!(
            p.validate_url("http://192.168.1.21:1234/v1/models")
                .is_err()
        );
        assert!(
            p.validate_url("https://192.168.1.20:1234/v1/models")
                .is_ok()
        );

        let v6 = TrustedHostPolicy::for_local_runtime("http://[fd12:3456::1]:8080").unwrap();
        assert!(v6.validate_url("http://[fd12:3456::1]:8080/x").is_ok());
        assert!(v6.validate_url("http://[fd12:3456::2]:8080/x").is_err());
    }

    #[test]
    fn local_runtime_policy_rejects_hostnames_and_link_local_over_http() {
        for url in [
            "http://lmstudio.local:1234",
            "http://example.com:1234",
            "http://169.254.169.254",
            "http://169.254.1.1:1234",
            "http://8.8.8.8:1234",
            "http://[fd00:ec2::254]:80",
        ] {
            let result = TrustedHostPolicy::for_local_runtime(url);
            assert!(result.is_err(), "{url} must be rejected");
        }
        // The plain policy never gains the private-IP allowance.
        let base = TrustedHostPolicy::for_base_url("http://192.168.1.20:1234");
        assert!(base.map_or(true, |p| {
            p.validate_url("http://192.168.1.20:1234/").is_err()
        }));
    }

    #[test]
    fn base_url_policy_pins_host_and_port() {
        let local = TrustedHostPolicy::for_base_url("http://localhost:11434").unwrap();
        assert!(local.validate_url("http://localhost:11434/v1/chat").is_ok());
        assert!(local.validate_url("http://localhost:8080/v1/chat").is_err());
        assert!(
            local
                .validate_url("http://127.0.0.1:11434/v1/chat")
                .is_err()
        );

        let v6 = TrustedHostPolicy::for_base_url("http://[::1]:1234/v1").unwrap();
        assert!(v6.validate_url("http://[::1]:1234/v1/models").is_ok());
        assert!(v6.validate_url("http://[::1]:9999/v1/models").is_err());

        let cloud = TrustedHostPolicy::for_base_url("https://API.groq.com/openai/v1").unwrap();
        assert!(
            cloud
                .validate_url("https://api.groq.com/openai/v1/x")
                .is_ok()
        );
        assert!(
            cloud
                .validate_url("https://api.groq.com:8443/openai/v1/x")
                .is_err()
        );
        assert!(
            cloud
                .validate_url("http://api.groq.com/openai/v1/x")
                .is_err()
        );

        assert!(TrustedHostPolicy::for_base_url("api.groq.com/v1").is_err());
        assert!(TrustedHostPolicy::for_base_url("ftp://example.com").is_err());
    }

    #[test]
    fn container_credentials_allow_plain_http_to_the_pod_identity_addresses() {
        let policy = TrustedHostPolicy::aws_container_creds_only();
        for url in [
            "http://169.254.170.2/v2/credentials/x",
            "http://169.254.170.23/v1/credentials",
            "http://[fd00:ec2::23]/v1/credentials",
            "http://[FD00:EC2::23]:80/v1/credentials",
        ] {
            assert!(policy.validate_url(url).is_ok(), "{url}");
        }
        assert!(policy.validate_url("http://[fd00:ec2::24]/v1").is_err());
        assert!(policy.validate_url("http://169.254.169.254/").is_err());
        let wider = TrustedHostPolicy::https_hosts(["[fd00:ec2::23]", "example.com"]);
        assert!(wider.validate_url("http://[fd00:ec2::23]/v1").is_err());
    }
}
