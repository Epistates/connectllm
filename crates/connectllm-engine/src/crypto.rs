//! Digest helpers over `aws-lc-rs`, plus lowercase hex encoding.

#[cfg(any(
    feature = "aws-auth",
    feature = "gcp-auth",
    feature = "batch",
    feature = "vcr"
))]
use std::fmt::Write as _;

use aws_lc_rs::digest;
#[cfg(any(feature = "aws-auth", feature = "gcp-auth"))]
use aws_lc_rs::hmac;

/// Computes the FIPS 180-4 SHA-256 digest.
pub(crate) fn sha256(data: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(digest::digest(&digest::SHA256, data).as_ref());
    out
}

/// Computes RFC 2104 HMAC-SHA256.
#[cfg(any(feature = "aws-auth", feature = "gcp-auth"))]
pub(crate) fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let key = hmac::Key::new(hmac::HMAC_SHA256, key);
    let mut out = [0u8; 32];
    out.copy_from_slice(hmac::sign(&key, data).as_ref());
    out
}

/// Lowercase hex encoding.
#[cfg(any(
    feature = "aws-auth",
    feature = "gcp-auth",
    feature = "batch",
    feature = "vcr"
))]
pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Lowercase hex SHA-256.
#[cfg(any(
    feature = "aws-auth",
    feature = "gcp-auth",
    feature = "batch",
    feature = "vcr"
))]
pub(crate) fn sha256_hex(data: &[u8]) -> String {
    hex_encode(&sha256(data))
}

/// Computes the FIPS 180-4 SHA-1 digest, for AWS SSO cache key filenames and Azure Service
/// Fabric certificate thumbprints.
#[cfg(any(feature = "aws-auth", feature = "azure-auth"))]
pub(crate) fn sha1(data: &[u8]) -> [u8; 20] {
    let mut out = [0u8; 20];
    out.copy_from_slice(digest::digest(&digest::SHA1_FOR_LEGACY_USE_ONLY, data).as_ref());
    out
}

/// Lowercase hex SHA-1.
#[cfg(feature = "aws-auth")]
pub(crate) fn sha1_hex(data: &[u8]) -> String {
    hex_encode(&sha1(data))
}

#[cfg(all(test, any(feature = "aws-auth", feature = "batch", feature = "vcr")))]
mod tests {
    use super::*;

    #[cfg(feature = "aws-auth")]
    #[test]
    fn sha1_matches_fips_180_4_vectors() {
        assert_eq!(sha1_hex(b""), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        assert_eq!(sha1_hex(b"abc"), "a9993e364706816aba3e25717850c26c9cd0d89d");
    }

    #[cfg(any(feature = "aws-auth", feature = "batch", feature = "vcr"))]
    #[test]
    fn sha256_matches_fips_180_4_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[cfg(feature = "aws-auth")]
    #[test]
    fn hmac_sha256_hashes_keys_longer_than_the_block() {
        // RFC 4231 test case 6: a 131-byte key.
        let key = [0xaau8; 131];
        let mac = hmac_sha256(
            &key,
            b"Test Using Larger Than Block-Size Key - Hash Key First",
        );
        assert_eq!(
            hex_encode(&mac),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }
}
