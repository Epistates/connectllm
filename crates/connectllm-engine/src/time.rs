//! Timestamp formatting and parsing shared by the providers and the AWS credential chain.

use jiff::{Timestamp, tz::TimeZone};

/// Formats Unix timestamp seconds as `YYYYMMDDTHHMMSSZ`.
#[cfg(any(test, feature = "aws-auth", feature = "gcp-auth"))]
pub(crate) fn format_amz_utc(unix_secs: u64) -> String {
    utc_timestamp(unix_secs)
        .strftime("%Y%m%dT%H%M%SZ")
        .to_string()
}

/// Formats Unix timestamp seconds as `YYYY-MM-DDTHH:MM:SSZ`.
#[cfg(any(test, feature = "aws-auth"))]
pub(crate) fn format_rfc3339_utc(unix_secs: u64) -> String {
    utc_timestamp(unix_secs)
        .strftime("%Y-%m-%dT%H:%M:%SZ")
        .to_string()
}

/// Converts Unix seconds to a [`Timestamp`], saturating at the latest instant jiff represents
/// (9999-12-30T22:00:00Z).
#[cfg(any(test, feature = "aws-auth", feature = "gcp-auth"))]
fn utc_timestamp(unix_secs: u64) -> Timestamp {
    i64::try_from(unix_secs)
        .ok()
        .and_then(|secs| Timestamp::from_second(secs).ok())
        .unwrap_or(Timestamp::MAX)
}

/// Parses an RFC 3339 UTC/offset timestamp into Unix epoch seconds.
///
/// A timestamp without an offset is read as UTC. Fractional seconds are dropped, and instants
/// before the Unix epoch return `None`.
pub(crate) fn parse_rfc3339_epoch_secs(ts: &str) -> Option<u64> {
    let ts = ts.trim();
    let instant = ts.parse::<Timestamp>().ok().or_else(|| {
        // jiff reads a bare date as midnight; RFC 3339 requires the time.
        if !ts.contains(['T', 't']) {
            return None;
        }
        let civil = ts.parse::<jiff::civil::DateTime>().ok()?;
        TimeZone::UTC.to_timestamp(civil).ok()
    })?;
    u64::try_from(instant.as_second()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amz_and_rfc3339_formatting_and_parsing() {
        assert_eq!(format_amz_utc(0), "19700101T000000Z");
        assert_eq!(format_amz_utc(951_868_799), "20000229T235959Z");
        assert_eq!(format_amz_utc(1_796_472_000), "20261205T120000Z");
        // Past the last instant jiff represents, formatting saturates.
        assert_eq!(format_amz_utc(253_402_207_199), "99991230T215959Z");
        assert_eq!(format_amz_utc(253_402_300_799), "99991230T220000Z");
        assert_eq!(format_amz_utc(u64::MAX), "99991230T220000Z");
        assert_eq!(format_rfc3339_utc(951_868_799), "2000-02-29T23:59:59Z");
        assert_eq!(format_rfc3339_utc(1_796_472_000), "2026-12-05T12:00:00Z");

        let noon = Some(1_796_472_000);
        assert_eq!(parse_rfc3339_epoch_secs("2026-12-05T12:00:00Z"), noon);
        assert_eq!(parse_rfc3339_epoch_secs(" 2026-12-05t12:00:00z "), noon);
        assert_eq!(parse_rfc3339_epoch_secs("2026-12-05T12:00:00.999Z"), noon);
        assert_eq!(parse_rfc3339_epoch_secs("2026-12-05T14:00:00+02:00"), noon);
        assert_eq!(parse_rfc3339_epoch_secs("2026-12-05T07:30:00-0430"), noon);
        assert_eq!(
            parse_rfc3339_epoch_secs("2026-12-05T12:00:00.5+00:00"),
            noon
        );
        // Without an offset the time is read as UTC.
        assert_eq!(parse_rfc3339_epoch_secs("2026-12-05T12:00:00"), noon);
        assert_eq!(
            parse_rfc3339_epoch_secs("2000-02-29T23:59:59Z"),
            Some(951_868_799)
        );
        assert_eq!(parse_rfc3339_epoch_secs("1970-01-01T00:00:00Z"), Some(0));

        assert_eq!(
            parse_rfc3339_epoch_secs("2016-12-31T23:59:60Z"),
            Some(1_483_228_799)
        );

        assert_eq!(parse_rfc3339_epoch_secs("2026-02-31T00:00:00Z"), None);
        assert_eq!(parse_rfc3339_epoch_secs("2026-12-05T12:00:00+99:00"), None);
        assert_eq!(parse_rfc3339_epoch_secs("1969-12-31T23:59:59Z"), None);
        assert_eq!(parse_rfc3339_epoch_secs("2026-12-05"), None);
        assert_eq!(parse_rfc3339_epoch_secs("2026-13-05T12:00:00Z"), None);
        assert_eq!(parse_rfc3339_epoch_secs("2026-12-05T24:00:00Z"), None);
        assert_eq!(parse_rfc3339_epoch_secs("not a time"), None);
        assert_eq!(parse_rfc3339_epoch_secs(""), None);
    }
}
