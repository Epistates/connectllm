# Security Policy

## Security Properties

- **TLS and crypto**: HTTPS uses `rustls` with the `aws-lc-rs` provider; hashing, HMAC and Ed25519
  also come from `aws-lc-rs`. OpenSSL and `native-tls` are banned in `deny.toml`. Every crate
  forbids `unsafe` code.
- **Credential isolation (`TrustedHostPolicy` and `AuthSigner`)**: a signer only signs requests to
  the hosts its policy allows. A policy built from a base URL pins its host and effective port.
  Plain `http://` is allowed only for loopback hosts or the dedicated metadata policies
  (`gce_metadata_only()`, `aws_imds_only()`). Redirects are never followed, so credentials cannot be
  forwarded to a redirect target. URLs with userinfo (`@`) are rejected. Joined request paths must
  stay under the base URL: dot segments, including percent-encoded and backslash forms, are
  rejected, and the final URL is re-checked after signing. `RawTransport` refuses caller-supplied
  auth and signing headers. STS, SSO and OIDC token hosts are pinned.
- **Secret hygiene**: `SecretString` redacts `Debug` and `Display` and zeroizes on drop. Credential
  types redact secrets in `Debug`. Error and log text passes through secret redaction, and
  `credential_process` stderr is redacted. The AWS SSO token cache is written atomically with mode
  0600.
- **Gateway**: keys are checked before the request body is read; bodies are size- and time-limited;
  keyless mode accepts only loopback binds and loopback `Host` values and requires JSON POSTs. See
  [docs/gateway.md](docs/gateway.md).
- **Audit ledger**: the gateway's SQLite ledger records token counts, costs, endpoints and models,
  never prompts, completions or plaintext keys. Events are chained with HMAC-SHA256, so anyone
  holding the ledger key can detect edits, deletions, re-ordering and truncation. Keep the key away
  from the ledger file for that to hold against someone with write access, and record the head hash
  externally to detect a rollback to an older copy. Virtual keys are random 256-bit secrets stored
  as SHA-256 hashes.

## Reporting a Vulnerability

Please **do not** open public GitHub issues for suspected security vulnerabilities.

Instead, report them privately through GitHub Security Advisories (`Security -> Advisories -> New
draft security advisory`) with:
- the affected crate(s) and version;
- reproduction steps or a proof of concept;
- your assessment of the impact.

We aim to acknowledge reports within 48 hours and to coordinate a fix before public disclosure.
