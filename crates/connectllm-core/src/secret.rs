use std::fmt;
use zeroize::Zeroizing;

/// A credential string whose memory is zeroed on drop and whose `Debug` output is redacted.
///
/// `Debug` prints `SecretString([REDACTED])`. The type implements neither `Display` nor
/// `Serialize`, so the value can only leave through [`expose_secret`](Self::expose_secret).
/// Clones are independent copies, and each is zeroed when it drops.
#[derive(Clone, PartialEq, Eq)]
pub struct SecretString(Zeroizing<String>);

impl SecretString {
    /// Wraps `value`. A `String` is moved in rather than copied; the caller's copy of a `&str`
    /// is not zeroed.
    pub fn new(value: impl Into<String>) -> Self {
        Self(Zeroizing::new(value.into()))
    }

    /// The secret in plain text. Call it only where the value is sent or compared, and don't
    /// log the result.
    pub fn expose_secret(&self) -> &str {
        self.0.as_str()
    }

    /// Whether the secret is the empty string.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl From<String> for SecretString {
    fn from(value: String) -> Self {
        Self::new(value)
    }
}

impl From<&str> for SecretString {
    fn from(value: &str) -> Self {
        Self::new(value)
    }
}

impl fmt::Debug for SecretString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SecretString([REDACTED])")
    }
}
