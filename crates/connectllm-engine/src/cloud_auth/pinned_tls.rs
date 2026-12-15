//! A transport that trusts exactly one server certificate, named by its SHA-1 thumbprint: how
//! Azure Service Fabric's managed identity endpoint, which serves a self-signed certificate,
//! is reached (`IDENTITY_SERVER_THUMBPRINT`).
//!
//! As in the Azure SDKs (MSAL Go, MSAL Python, MSAL.NET), the end-entity certificate's DER
//! must hash to the thumbprint; the chain and the host name are not checked, since the
//! certificate is self-signed and the endpoint is an IP address. The TLS handshake signature
//! is still verified against that certificate, so the server must hold its private key.

use crate::transport::{HttpTransport, TransportConfig};
use connectllm_core::LlmError;
use rustls::DigitallySignedStruct;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{CryptoProvider, WebPkiSupportedAlgorithms};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use std::sync::Arc;

/// A certificate thumbprint: the SHA-1 of a certificate's DER encoding.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Thumbprint([u8; 20]);

impl Thumbprint {
    /// Parses a thumbprint as 40 hex digits in either case, ignoring `:` separators and
    /// whitespace (`AB:CD …` as some tools print it).
    pub(crate) fn parse(value: &str) -> Result<Self, LlmError> {
        let hex: Vec<u8> = value
            .bytes()
            .filter(|b| *b != b':' && !b.is_ascii_whitespace())
            .collect();
        let digit = |b: u8| (b as char).to_digit(16).map(|d| d as u8);
        let mut out = [0u8; 20];
        if hex.len() != 40 {
            return Err(Self::invalid());
        }
        for (i, pair) in hex.chunks(2).enumerate() {
            let (Some(hi), Some(lo)) = (digit(pair[0]), digit(pair[1])) else {
                return Err(Self::invalid());
            };
            out[i] = hi << 4 | lo;
        }
        Ok(Self(out))
    }

    fn invalid() -> LlmError {
        LlmError::auth_expired(
            "IDENTITY_SERVER_THUMBPRINT must be a SHA-1 certificate thumbprint (40 hex digits)",
        )
    }

    /// Whether `cert` hashes to this thumbprint, compared in constant time.
    fn matches(&self, cert: &[u8]) -> bool {
        let digest = crate::crypto::sha1(cert);
        digest
            .iter()
            .zip(self.0.iter())
            .fold(0u8, |acc, (a, b)| acc | (a ^ b))
            == 0
    }
}

impl std::fmt::Debug for Thumbprint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for b in self.0 {
            write!(f, "{b:02X}")?;
        }
        Ok(())
    }
}

/// Accepts only the certificate with the pinned thumbprint.
#[derive(Debug)]
struct ThumbprintVerifier {
    thumbprint: Thumbprint,
    algorithms: WebPkiSupportedAlgorithms,
}

impl ServerCertVerifier for ThumbprintVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        if self.thumbprint.matches(end_entity.as_ref()) {
            Ok(ServerCertVerified::assertion())
        } else {
            Err(rustls::Error::InvalidCertificate(
                rustls::CertificateError::ApplicationVerificationFailure,
            ))
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(message, cert, dss, &self.algorithms)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(message, cert, dss, &self.algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.algorithms.supported_schemes()
    }
}

/// A transport, without proxy or redirects, that trusts only the server certificate with
/// `thumbprint`. Use it only for the endpoint that certificate belongs to.
pub(crate) fn thumbprint_pinned_transport(
    thumbprint: Thumbprint,
) -> Result<HttpTransport, LlmError> {
    let provider: CryptoProvider = rustls::crypto::aws_lc_rs::default_provider();
    let verifier = ThumbprintVerifier {
        thumbprint,
        algorithms: provider.signature_verification_algorithms,
    };
    let mut tls = rustls::ClientConfig::builder_with_provider(Arc::new(provider))
        .with_safe_default_protocol_versions()
        .map_err(|err| LlmError::transient(format!("failed to configure TLS: {err}")))?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(verifier))
        .with_no_client_auth();
    tls.alpn_protocols = vec![b"http/1.1".to_vec()];
    let config = TransportConfig::default();
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .connect_timeout(config.connect_timeout)
        .timeout(config.request_timeout)
        .read_timeout(config.request_timeout)
        .tls_backend_preconfigured(tls)
        .build()
        .map_err(|err| {
            LlmError::transient(format!("failed to build pinned TLS HTTP client: {err}"))
        })?;
    Ok(HttpTransport::from_reqwest(client))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thumbprints_parse_in_either_case_with_separators() {
        let upper = Thumbprint::parse("0123456789ABCDEF0123456789ABCDEF01234567").unwrap();
        let lower = Thumbprint::parse("0123456789abcdef0123456789abcdef01234567").unwrap();
        let colons =
            Thumbprint::parse("01:23:45:67:89:AB:CD:EF:01:23:45:67:89:AB:CD:EF:01:23:45:67")
                .unwrap();
        assert_eq!(upper, lower);
        assert_eq!(upper, colons);
        for bad in [
            "",
            "0123456789ABCDEF0123456789ABCDEF0123456",
            "0123456789ABCDEF0123456789ABCDEF012345678",
            "0123456789ABCDEF0123456789ABCDEF0123456G",
            // A SHA-256 thumbprint is not accepted.
            "0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF",
        ] {
            assert!(Thumbprint::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn only_the_exact_certificate_matches() {
        let cert = b"certificate der bytes";
        let hex: String = crate::crypto::sha1(cert)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let pin = Thumbprint::parse(&hex).unwrap();
        assert!(pin.matches(cert));
        assert!(!pin.matches(b"certificate der byteS"));
        assert!(!pin.matches(b""));
    }
}
