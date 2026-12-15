//! Tests of crate-private code: the ingress dialect codecs and the OTLP span builder. They were
//! integration tests until that code stopped being public; each file keeps the name of the
//! integration test file it came from.

mod dialect_sdk_shapes;
mod dialect_translation;
mod gateway_e2e;
mod gateway_hardening;
