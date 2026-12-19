//! Append-only SQLite audit and spend ledger.
//!
//! Every event is chained to the one before it with HMAC-SHA256 under a key that is held
//! outside the database ([`LedgerKey`]). A singleton `ledger_head` row records the sequence
//! number and hash of the newest event, also under the key, so deleting the newest rows is
//! detected as well as editing or deleting older ones. Spend comes from verified events plus pending
//! estimates whose MACs are bound to the signed head.
//! `BEFORE UPDATE` and `BEFORE DELETE` triggers abort any SQL that tries to change events.
//!
//! Limits: someone with write access to the file and an older copy of the head row can roll the
//! ledger back to that older state. Record [`LedgerHead::entry_hash`] somewhere else from time to
//! time (the admin endpoint returns it) if that matters to you.
//!
//! All writes run on one dedicated thread that owns the read-write connection; async callers
//! send it jobs and await the reply, so no SQLite call blocks a tokio worker. Full chain
//! verification and pending-spend listings run on a second thread with a read-only connection,
//! inside one read transaction, so a long scan never delays settlements.
//!
//! One process writes a ledger file at a time: [`AuditLedger::open`] takes an exclusive lock on
//! `<ledger>.lock` and holds it while the ledger is open. Ledgers opened again in the same
//! process share the lock.
//!
//! The signed head covers the set of pending reservations through an order-independent digest:
//! the XOR of a keyed PRF of each reservation (never stored), plus their count. Inserting or
//! retiring a reservation updates the digest in constant time, so a write costs the same with
//! one outstanding call or ten thousand. Without the key the PRF values are unknown, so rows
//! cannot be removed, added or edited without the head failing to verify.
//!
//! The same database keeps the gateway's OpenAI background responses (`background_responses`):
//! who submitted each one, where it runs, what has been billed for it so far (tokens and
//! microdollars) and whether its final usage was billed. Each row carries its own MAC. Every
//! event that bills a background response bills only what the record does not already hold,
//! and updates the record in the same transaction, so a crash leaves both or neither and no
//! usage is billed twice, whichever connection reports it first. The table keeps at most [`BACKGROUND_MAX_RECORDS`] rows, none older than
//! [`BACKGROUND_MAX_AGE_MS`]; the oldest are dropped when a new one is added.

use aws_lc_rs::hmac;
use rusqlite::{Connection, OpenFlags, OptionalExtension, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{
    Arc, LazyLock, Mutex, Weak,
    atomic::{AtomicBool, Ordering},
};
use tokio::sync::mpsc;
use tokio::sync::oneshot;

/// Schema version written to `PRAGMA user_version`. Versions 2 to 4 are upgraded atomically
/// on open.
pub const LEDGER_SCHEMA_VERSION: i64 = 5;

/// The most background responses the ledger remembers. The oldest are forgotten first.
pub(crate) const BACKGROUND_MAX_RECORDS: u64 = 10_000;

/// How long the ledger remembers a background response: 30 days, as long as OpenAI keeps a
/// stored response by default.
pub(crate) const BACKGROUND_MAX_AGE_MS: u64 = 30 * 24 * 60 * 60 * 1000;

const BACKGROUND_TABLE: &str = "CREATE TABLE IF NOT EXISTS background_responses(
    id TEXT PRIMARY KEY,
    owner TEXT,
    endpoint TEXT NOT NULL,
    model TEXT NOT NULL,
    billed_input INTEGER NOT NULL,
    billed_output INTEGER NOT NULL,
    billed_cached INTEGER NOT NULL,
    billed_reasoning INTEGER NOT NULL,
    billed_cost INTEGER NOT NULL,
    settled INTEGER NOT NULL,
    created_ms INTEGER NOT NULL,
    stream_request TEXT,
    mac TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS background_responses_created ON background_responses(created_ms);
CREATE INDEX IF NOT EXISTS background_responses_stream_request
    ON background_responses(stream_request);";

/// Environment variable that holds the ledger HMAC key as hex.
pub const LEDGER_KEY_ENV: &str = "CONNECTLLM_LEDGER_KEY";

const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const MIN_KEY_BYTES: usize = 32;

/// Errors from the audit ledger.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LedgerError {
    /// A SQLite call failed.
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    /// Creating the ledger directory, writing a generated key file, or starting the writer
    /// thread failed.
    #[error("ledger I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// The database has a schema version other than [`LEDGER_SCHEMA_VERSION`].
    #[error("ledger schema: {0}")]
    Schema(String),
    /// The HMAC key could not be read or generated, is not valid hex, or is shorter than 32
    /// bytes. A well-formed but wrong key shows up as [`ChainBroken`](Self::ChainBroken).
    #[error("ledger key: {0}")]
    Key(String),
    /// An event, a link between events, or the head row does not verify under the key: the
    /// ledger was tampered with or corrupted, or the key is not the one it was written with.
    #[error("ledger chain is broken: {0}")]
    ChainBroken(String),
    /// Reconciliation requires an outstanding reservation for both identifiers.
    #[error("no matching pending reservation")]
    NoReservation,
    /// The thread that owns the SQLite connection has stopped, so nothing can be read or
    /// written.
    #[error("ledger writer thread has stopped")]
    WriterGone,
    /// The writer queue is full or the database is locked by another connection. Nothing was
    /// written; retrying shortly can succeed.
    #[error("ledger is busy; retry shortly")]
    Busy,
    /// Another process holds the ledger's lock file: run one gateway per ledger, and stop it
    /// before changing the ledger offline.
    #[error(
        "ledger is in use by another process (lock file `{0}`); run one gateway per ledger, or stop it first"
    )]
    Locked(String),
}

impl LedgerError {
    /// True when the failure is temporary contention rather than a broken ledger.
    pub fn is_busy(&self) -> bool {
        match self {
            Self::Busy => true,
            Self::Sqlite(err) => matches!(
                err.sqlite_error_code(),
                Some(rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked)
            ),
            _ => false,
        }
    }

    /// True when the ledger can no longer be trusted or written: tampering, a lost writer, or a
    /// storage failure. Contention, a missing reservation and values out of range affect only
    /// the call that hit them.
    pub(crate) fn is_fatal(&self) -> bool {
        match self {
            Self::NoReservation | Self::Busy | Self::Schema(_) => false,
            Self::Sqlite(err) => {
                !(self.is_busy()
                    || err.sqlite_error_code() == Some(rusqlite::ErrorCode::ConstraintViolation))
            }
            _ => true,
        }
    }
}

/// One audited request: who called what, the usage and cost, and the outcome.
///
/// Holds no prompt or response content and no secrets.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[non_exhaustive]
pub struct AuditEntry {
    /// When the request finished, in milliseconds since the Unix epoch.
    pub timestamp_ms: u64,
    /// Gateway request id.
    pub request_id: String,
    /// The virtual key's id, or `anonymous` when authentication is off.
    pub key_id: String,
    /// The ingress API, such as `openai_chat`, `anthropic_messages`, `embeddings` or `rerank`.
    pub ingress_dialect: String,
    /// Reported, estimated, partial, unavailable or free. Absent on legacy entries.
    #[serde(default)]
    pub usage_source: Option<String>,
    /// Id of the endpoint that served the request.
    pub endpoint: String,
    /// The model the upstream reported, or the requested model when it reported none.
    pub model: String,
    /// Input tokens, including cached ones.
    pub input_tokens: u64,
    /// Output tokens, including reasoning tokens.
    pub output_tokens: u64,
    /// Input tokens served from the provider's prompt cache.
    pub cached_input_tokens: u64,
    /// Output tokens spent on reasoning.
    pub reasoning_tokens: u64,
    /// Settled cost in microdollars. Pending reservations are tracked separately.
    pub cost_microdollars: u64,
    /// Time from receiving the request to settling it, in milliseconds.
    pub latency_ms: u64,
    /// Completion status. A failed stream can record 502 after sending HTTP 200.
    /// A disconnect after dispatch records 499.
    pub status: u16,
    /// Whether the operator marked the endpoint as zero-data-retention.
    pub zdr: bool,
    /// Whether the raw request body was forwarded unchanged.
    pub passthrough: bool,
}

/// An authenticated cost estimate awaiting a final outcome.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PendingSpend {
    /// Virtual key that owns this reservation.
    pub key_id: String,
    /// Gateway request identifier to correlate with operator records.
    pub request_id: String,
    /// Amount counted against the key until settlement.
    pub estimated_microdollars: u64,
}

/// Verified spend of one virtual key, including outstanding reservations.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct KeySpendSummary {
    /// The virtual key's id (`anonymous` for unauthenticated requests).
    pub key_id: String,
    /// Settlements plus pending estimates in microdollars (1e-6 USD).
    pub spent_microdollars: u64,
}

/// The newest event in the chain, as recorded in the MAC-protected head row.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LedgerHead {
    /// Sequence number (row id) of the newest event; 0 for an empty ledger.
    pub seq: u64,
    /// Chain hash of the newest event; all zeros for an empty ledger.
    pub entry_hash: String,
}

/// How much of the chain [`AuditLedger::verify`] re-checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyMode {
    /// Re-check every event from the first one.
    Full,
    /// Check only events added since the last successful verification, plus the head row.
    Incremental,
}

/// Result of a successful verification.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChainStatus {
    /// Total events in the chain.
    pub event_count: u64,
    /// Events whose links were checked by this call.
    pub newly_verified: u64,
    /// The head row the chain was verified against.
    pub head: LedgerHead,
}

/// HMAC-SHA256 key for the ledger chain. Keep it outside the database.
#[derive(Clone)]
pub struct LedgerKey(Vec<u8>);

impl std::fmt::Debug for LedgerKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LedgerKey([REDACTED])")
    }
}

impl LedgerKey {
    /// Wraps raw key bytes; at least 32 bytes are required.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, LedgerError> {
        if bytes.len() < MIN_KEY_BYTES {
            return Err(LedgerError::Key(format!(
                "ledger key must be at least {MIN_KEY_BYTES} bytes, got {}",
                bytes.len()
            )));
        }
        Ok(Self(bytes.to_vec()))
    }

    /// Parses a hex-encoded key (at least 64 hex characters).
    pub fn from_hex(hex: &str) -> Result<Self, LedgerError> {
        let hex = hex.trim();
        if !hex.is_ascii() || !hex.len().is_multiple_of(2) {
            return Err(LedgerError::Key(
                "ledger key must be even-length ASCII hex".into(),
            ));
        }
        let bytes = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16))
            .collect::<Result<Vec<u8>, _>>()
            .map_err(|_| LedgerError::Key("ledger key is not valid hex".into()))?;
        Self::from_bytes(&bytes)
    }

    /// Generates a random 32-byte key.
    pub fn generate() -> Result<Self, LedgerError> {
        use aws_lc_rs::rand::{SecureRandom, SystemRandom};
        let mut bytes = vec![0u8; MIN_KEY_BYTES];
        SystemRandom::new()
            .fill(&mut bytes)
            .map_err(|_| LedgerError::Key("system random number generator failed".into()))?;
        Ok(Self(bytes))
    }

    fn to_hex(&self) -> String {
        crate::auth::hex_encode(&self.0)
    }

    /// Finds the key for the ledger at `ledger_path`, in this order:
    /// 1. the `CONNECTLLM_LEDGER_KEY` environment variable (hex);
    /// 2. the file at `key_path` (hex), when given;
    /// 3. the file `<ledger_path>.key` next to the ledger, created with mode 0600 and a random
    ///    key when it doesn't exist yet. This default keeps the key out of the database but not
    ///    out of the same directory, so a warning is logged; set one of the first two for real
    ///    tamper evidence.
    pub fn resolve(ledger_path: &Path, key_path: Option<&Path>) -> Result<Self, LedgerError> {
        if let Ok(hex) = std::env::var(LEDGER_KEY_ENV)
            && !hex.trim().is_empty()
        {
            return Self::from_hex(&hex);
        }
        if let Some(path) = key_path {
            return Self::read_key_file(path);
        }
        let sibling = sibling_key_path(ledger_path);
        if sibling.exists() {
            return Self::read_key_file(&sibling);
        }
        let key = Self::generate()?;
        write_private_file(&sibling, key.to_hex().as_bytes())?;
        tracing::warn!(
            path = %sibling.display(),
            "generated a ledger HMAC key next to the ledger; set {LEDGER_KEY_ENV} or `ledger_key_path` to keep it elsewhere"
        );
        Ok(key)
    }

    fn read_key_file(path: &Path) -> Result<Self, LedgerError> {
        let raw = std::fs::read_to_string(path).map_err(|err| {
            LedgerError::Key(format!(
                "failed reading ledger key `{}`: {err}",
                path.display()
            ))
        })?;
        Self::from_hex(&raw)
    }
}

fn sibling_key_path(ledger_path: &Path) -> PathBuf {
    let mut name = ledger_path.as_os_str().to_os_string();
    name.push(".key");
    PathBuf::from(name)
}

/// Creates `path` with owner-only permissions and writes `contents`; fails if it already exists.
fn write_private_file(path: &Path, contents: &[u8]) -> Result<(), LedgerError> {
    use std::io::Write as _;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    let mut file = opts.open(path)?;
    file.write_all(contents)?;
    file.sync_all()?;
    Ok(())
}

/// A background response the gateway submitted, as the ledger keeps it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BackgroundRecord {
    /// The provider's response id.
    pub id: String,
    /// The virtual key that submitted it; `None` on a gateway without keys.
    pub owner: Option<String>,
    pub endpoint: String,
    pub model: String,
    /// What the ledger has billed for this response so far, over all its events.
    pub billed: Billed,
    /// True once the provider's final usage was billed. Nothing more is billed after that.
    pub settled: bool,
    /// When the gateway submitted it, in milliseconds since the Unix epoch.
    pub created_ms: u64,
    /// The gateway request id of the stream that submitted it, whose own event (and budget
    /// hold) may still be pending. Reconciling that hold bills against this record.
    pub stream_request: Option<String>,
}

/// Tokens and microdollars billed for one background response so far.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Billed {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_input_tokens: u64,
    pub reasoning_tokens: u64,
    pub cost_microdollars: u64,
}

impl Billed {
    fn of(entry: &AuditEntry) -> Self {
        Self {
            input_tokens: entry.input_tokens,
            output_tokens: entry.output_tokens,
            cached_input_tokens: entry.cached_input_tokens,
            reasoning_tokens: entry.reasoning_tokens,
            cost_microdollars: entry.cost_microdollars,
        }
    }

    /// The larger of each amount.
    fn max(self, other: Self) -> Self {
        Self {
            input_tokens: self.input_tokens.max(other.input_tokens),
            output_tokens: self.output_tokens.max(other.output_tokens),
            cached_input_tokens: self.cached_input_tokens.max(other.cached_input_tokens),
            reasoning_tokens: self.reasoning_tokens.max(other.reasoning_tokens),
            cost_microdollars: self.cost_microdollars.max(other.cost_microdollars),
        }
    }

    /// What `total` adds to these amounts, never below zero. Cached input stays within the
    /// input and reasoning within the output.
    fn left_of(self, total: Self) -> Self {
        let input_tokens = total.input_tokens.saturating_sub(self.input_tokens);
        let output_tokens = total.output_tokens.saturating_sub(self.output_tokens);
        Self {
            input_tokens,
            output_tokens,
            cached_input_tokens: total
                .cached_input_tokens
                .saturating_sub(self.cached_input_tokens)
                .min(input_tokens),
            reasoning_tokens: total
                .reasoning_tokens
                .saturating_sub(self.reasoning_tokens)
                .min(output_tokens),
            cost_microdollars: total
                .cost_microdollars
                .saturating_sub(self.cost_microdollars),
        }
    }

    fn is_zero(self) -> bool {
        self == Self::default()
    }

    fn apply_to(self, entry: &mut AuditEntry) {
        entry.input_tokens = self.input_tokens;
        entry.output_tokens = self.output_tokens;
        entry.cached_input_tokens = self.cached_input_tokens;
        entry.reasoning_tokens = self.reasoning_tokens;
        entry.cost_microdollars = self.cost_microdollars;
    }
}

/// Outstanding background liabilities are counted as committed spend on restart.
#[derive(Default)]
pub(crate) struct HoldChange {
    pub retained: u64,
    pub released: u64,
}

const BACKGROUND_HOLD: &str = "background:";

/// A change to a background response written in the same transaction as an audit event.
///
/// For [`Stream`](Self::Stream) and [`Settle`](Self::Settle) the event carries everything the
/// caller knows the response has cost in all. The ledger bills only the part of it that the
/// record does not already hold, and adds that to the record: so a usage reported on two
/// connections, or an estimate followed by the final usage, is billed once.
#[derive(Debug, Clone)]
pub(crate) enum BackgroundWrite {
    /// The event bills a unary submission: remember the response, with the event as what was
    /// billed.
    Remember(BackgroundRecord),
    /// The event is the submitting stream's own (it retires the stream's reservation, so it is
    /// always written). `final` is true when the stream showed the final usage, which settles
    /// the response. A response settled already gets a zero event. An unknown one (its record
    /// could not be written) is billed in full.
    Stream { id: String, r#final: bool },
    /// The event bills the final usage a follow-up saw. Nothing is written when the response is
    /// unknown or settled; when nothing is left to bill, the response is marked settled without
    /// an event.
    Settle(String),
}

type Job = Box<dyn FnOnce(&mut LedgerDb) + Send>;

/// Capacity acquired before dispatch. Sending on this permit cannot suspend, even if
/// other calls have filled the queue while a provider was running.
pub(crate) struct WriteSlot {
    permit: mpsc::OwnedPermit<Job>,
    failed: Arc<AtomicBool>,
}

impl WriteSlot {
    fn enqueue<T: Send + 'static>(
        self,
        job: impl FnOnce(&mut LedgerDb) -> Result<T, LedgerError> + Send + 'static,
    ) -> oneshot::Receiver<Result<T, LedgerError>> {
        let (tx, rx) = oneshot::channel();
        self.permit.send(Box::new(move |db| {
            let result = job(db);
            if let Err(err) = &result {
                if err.is_fatal() {
                    self.failed.store(true, Ordering::Release);
                }
                tracing::error!(error = %err, fatal = err.is_fatal(), "ledger write failed");
            }
            let _ = tx.send(result);
        }));
        rx
    }

    /// Appends `entry`, with `background` in the same transaction. The reply is `None` when a
    /// [`BackgroundWrite::Settle`] wrote no event.
    pub(crate) fn settle(
        self,
        entry: AuditEntry,
        background: Option<BackgroundWrite>,
    ) -> oneshot::Receiver<Result<Option<String>, LedgerError>> {
        self.enqueue(move |db| db.append_with(&entry, false, background.as_ref()))
    }

    /// Publish only after a successful transaction. A failed write leaves its hold intact.
    pub(crate) fn settle_then(
        self,
        entry: AuditEntry,
        background: BackgroundWrite,
        after: impl FnOnce(Option<&AuditEntry>, HoldChange) + Send + 'static,
    ) -> oneshot::Receiver<Result<Option<String>, LedgerError>> {
        self.enqueue(move |db| {
            let mut change = HoldChange::default();
            let written = db.append_billed(&entry, false, Some(&background), &mut change)?;
            after(written.as_ref().map(|(_, e)| e), change);
            Ok(written.map(|(hash, _)| hash))
        })
    }

    pub(crate) fn hold(
        self,
        key: String,
        id: String,
        amount: u64,
    ) -> oneshot::Receiver<Result<(), LedgerError>> {
        self.enqueue(move |db| db.update_hold(&key, &id, Some(amount)))
    }

    /// Queued after the matching insert, on the same FIFO writer. An unsent request
    /// must leave neither a charge nor an outstanding estimate.
    pub(crate) fn void(self, key: String, id: String) {
        drop(self.enqueue(move |db| db.update_hold(&key, &id, None)));
    }
}

/// Embedded SQLite audit and microdollar spend ledger with an HMAC-SHA256 chain.
/// Never stores raw prompt payloads or plaintext API keys.
pub struct AuditLedger {
    jobs: mpsc::Sender<Job>,
    /// Read-only connection for full scans; `None` for in-memory ledgers.
    reads: Option<mpsc::Sender<Job>>,
    failed: Arc<AtomicBool>,
}

impl AuditLedger {
    /// Opens (or creates) the ledger at `path` for writing. Refuses databases with an unknown
    /// schema version and databases whose head row was not written with `key`.
    ///
    /// Takes an exclusive lock on `<path>.lock` for as long as the ledger is open, and fails
    /// with [`LedgerError::Locked`] when another process holds it: two gateways sharing a ledger
    /// would each admit spend against a budget the other cannot see.
    pub fn open(path: impl AsRef<Path>, key: LedgerKey) -> Result<Self, LedgerError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let lock = LedgerLock::acquire(path)?;
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL; PRAGMA synchronous = FULL; PRAGMA busy_timeout = 5000; PRAGMA foreign_keys = ON;",
        )?;
        let db = LedgerDb::init(conn, key.clone())?;
        let reader = LedgerDb::reader(open_read_only_connection(path)?, &key);
        Self::start(db, Some(reader), Some(lock))
    }

    /// Opens an existing ledger without writing to it and without taking its lock, so it can be
    /// inspected while a gateway serves from it. Refuses ledgers that need a schema upgrade.
    /// Every write fails.
    pub fn open_read_only(path: impl AsRef<Path>, key: LedgerKey) -> Result<Self, LedgerError> {
        let conn = open_read_only_connection(path.as_ref())?;
        let version: i64 = conn.query_row("PRAGMA user_version", [], |row| row.get(0))?;
        if version != LEDGER_SCHEMA_VERSION {
            return Err(LedgerError::Schema(format!(
                "ledger schema version {version} needs an upgrade to {LEDGER_SCHEMA_VERSION}; open it read-write with the gateway stopped"
            )));
        }
        let mut db = LedgerDb::reader(conn, &key);
        db.head()?;
        Self::start(db, None, None)
    }

    /// Opens an empty ledger that lives in memory and disappears when dropped. For tests and
    /// embedding.
    pub fn open_in_memory(key: LedgerKey) -> Result<Self, LedgerError> {
        Self::start(
            LedgerDb::init(Connection::open_in_memory()?, key)?,
            None,
            None,
        )
    }

    fn start(
        db: LedgerDb,
        reader: Option<LedgerDb>,
        lock: Option<Arc<LedgerLock>>,
    ) -> Result<Self, LedgerError> {
        let (tx, rx) = mpsc::channel::<Job>(1024);
        // The writer thread owns the lock, so it is released only after the last queued write.
        spawn_worker("connectllm-ledger", db, rx, lock)?;
        let reads = match reader {
            Some(reader) => {
                let (read_tx, read_rx) = mpsc::channel::<Job>(64);
                spawn_worker("connectllm-ledger-read", reader, read_rx, None)?;
                Some(read_tx)
            }
            None => None,
        };
        Ok(Self {
            jobs: tx,
            reads,
            failed: Arc::default(),
        })
    }

    async fn call<T: Send + 'static>(
        &self,
        f: impl FnOnce(&mut LedgerDb) -> Result<T, LedgerError> + Send + 'static,
    ) -> Result<T, LedgerError> {
        Self::send(&self.jobs, &self.failed, f).await
    }

    /// Runs `f` inside one read transaction on the read-only connection (the writer for
    /// in-memory ledgers), so long scans see one consistent snapshot without blocking writes.
    async fn call_read<T: Send + 'static>(
        &self,
        f: impl FnOnce(&mut LedgerDb) -> Result<T, LedgerError> + Send + 'static,
    ) -> Result<T, LedgerError> {
        let queue = self.reads.as_ref().unwrap_or(&self.jobs);
        Self::send(queue, &self.failed, move |db| db.snapshot(f)).await
    }

    async fn send<T: Send + 'static>(
        queue: &mpsc::Sender<Job>,
        failed: &Arc<AtomicBool>,
        f: impl FnOnce(&mut LedgerDb) -> Result<T, LedgerError> + Send + 'static,
    ) -> Result<T, LedgerError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        let failed = failed.clone();
        queue
            .send(Box::new(move |db| {
                let result = f(db);
                if matches!(&result, Err(err) if err.is_fatal()) {
                    failed.store(true, Ordering::Release);
                }
                let _ = reply_tx.send(result);
            }))
            .await
            .map_err(|_| LedgerError::WriterGone)?;
        reply_rx.await.map_err(|_| LedgerError::WriterGone)?
    }

    /// Appends one event and returns its chain hash.
    pub async fn record(&self, entry: AuditEntry) -> Result<String, LedgerError> {
        self.call(move |db| db.append(&entry)).await
    }

    /// Remembers a background response before the event that bills its submission, for a
    /// stream that shows the response id before it ends. Drops the oldest records past the
    /// retention limits.
    pub(crate) async fn remember_background(
        &self,
        record: BackgroundRecord,
    ) -> Result<(), LedgerError> {
        self.call(move |db| {
            let tx = db
                .conn
                .transaction_with_behavior(TransactionBehavior::Immediate)?;
            insert_background(&tx, &db.key, &record, BACKGROUND_MAX_RECORDS)?;
            tx.commit()?;
            Ok(())
        })
        .await
    }

    /// The background response `id`, checked against its MAC, or `None` when the ledger does
    /// not know it.
    pub(crate) async fn background_response(
        &self,
        id: &str,
    ) -> Result<Option<BackgroundRecord>, LedgerError> {
        let id = id.to_owned();
        self.call(move |db| read_background(&db.conn, &db.key, &id))
            .await
    }

    /// Lists verified outstanding estimates. A live request may still be settling.
    pub async fn pending_spend(&self) -> Result<Vec<PendingSpend>, LedgerError> {
        self.call_read(|db| {
            db.verify(VerifyMode::Full)?;
            db.holds()
        })
        .await
    }

    /// Replaces an unresolved estimate with the verified outcome after an interruption.
    /// Use offline with the gateway stopped. Repeating this operation fails with
    /// [`LedgerError::NoReservation`] and cannot append another charge.
    ///
    /// When the hold belongs to a stream that submitted a background response, `entry` is
    /// billed like that stream's own event: only what the response's record does not hold yet
    /// (nothing, if a retrieval already billed its final usage), and the record counts it, so
    /// a later retrieval bills only the rest.
    pub async fn reconcile_pending(&self, entry: AuditEntry) -> Result<String, LedgerError> {
        self.call(move |db| {
            db.verify(VerifyMode::Full)?;
            db.holds()?;
            Ok(db
                .append_with(&entry, true, None)?
                .expect("an event without a background write is always appended"))
        })
        .await
    }

    /// Appends one event without waiting for the write. Failures are logged at error level.
    /// For use from `Drop` and other places that cannot await.
    pub fn record_detached(&self, entry: AuditEntry) {
        let failed = self.failed.clone();
        let sent = self.jobs.try_send(Box::new(move |db| {
            if let Err(err) = db.append(&entry) {
                if err.is_fatal() {
                    failed.store(true, Ordering::Release);
                }
                tracing::error!(request_id = %entry.request_id, error = %err, "audit ledger write failed");
            }
        }));
        if sent.is_err() {
            self.failed.store(true, Ordering::Release);
            tracing::error!("audit ledger queue unavailable, event not recorded");
        }
    }

    /// Waits until every write queued before this call has been applied.
    pub async fn flush(&self) -> Result<(), LedgerError> {
        self.call(|_| Ok(())).await?;
        if self.healthy() {
            Ok(())
        } else {
            Err(LedgerError::Schema("audit write failed".into()))
        }
    }

    /// Fails when the writer has stopped or a write failed, and reports [`LedgerError::Busy`]
    /// when the queue is full.
    pub(crate) fn writable(&self) -> Result<(), LedgerError> {
        if self.failed.load(Ordering::Acquire) || self.jobs.is_closed() {
            Err(LedgerError::WriterGone)
        } else if self.jobs.capacity() == 0 {
            Err(LedgerError::Busy)
        } else {
            Ok(())
        }
    }

    pub(crate) fn healthy(&self) -> bool {
        !self.failed.load(Ordering::Acquire) && !self.jobs.is_closed() && self.jobs.capacity() > 0
    }

    pub(crate) fn backlog(&self) -> usize {
        self.jobs.max_capacity() - self.jobs.capacity()
    }

    pub(crate) fn try_write_slot(&self) -> Option<WriteSlot> {
        Some(WriteSlot {
            permit: self.jobs.clone().try_reserve_owned().ok()?,
            failed: self.failed.clone(),
        })
    }

    #[cfg(test)]
    async fn hold(&self, key: String, id: String, amount: u64) -> Result<(), LedgerError> {
        self.call(move |db| db.update_hold(&key, &id, Some(amount)))
            .await
    }

    /// Verified spend, including unresolved dispatches after an interruption.
    pub async fn key_spent_microdollars(&self, key_id: &str) -> Result<u64, LedgerError> {
        let id = key_id.to_owned();
        self.call(move |db| {
            db.verify(VerifyMode::Incremental)?;
            let mut total = db.balances.get(&id).copied().unwrap_or_default();
            for hold in db.holds()? {
                if hold.key_id == id {
                    total = total.saturating_add(hold.estimated_microdollars);
                }
            }
            Ok(total)
        })
        .await
    }

    /// Verified balances including outstanding estimates, in key order.
    pub async fn summary_by_key(&self) -> Result<Vec<KeySpendSummary>, LedgerError> {
        Ok(self.verified_summary(VerifyMode::Incremental).await?.1)
    }

    pub(crate) async fn verified_summary(
        &self,
        mode: VerifyMode,
    ) -> Result<(ChainStatus, Vec<KeySpendSummary>), LedgerError> {
        let job = move |db: &mut LedgerDb| {
            let status = db.verify(mode)?;
            let mut totals = db.balances.clone();
            for hold in db.holds()? {
                let total = totals.entry(hold.key_id).or_default();
                *total = total.saturating_add(hold.estimated_microdollars);
            }
            Ok((
                status,
                totals
                    .into_iter()
                    .map(|(key_id, spent_microdollars)| KeySpendSummary {
                        key_id,
                        spent_microdollars,
                    })
                    .collect(),
            ))
        };
        match mode {
            VerifyMode::Full => self.call_read(job).await,
            VerifyMode::Incremental => self.call(job).await,
        }
    }

    /// Number of events in the chain, read from the head row without verifying it.
    pub async fn event_count(&self) -> Result<u64, LedgerError> {
        self.call(|db| Ok(read_head_row(&db.conn)?.0)).await
    }

    /// The head row: the newest event's sequence number and chain hash. Fails with
    /// [`LedgerError::ChainBroken`] when the head row is missing or its MAC does not verify.
    pub async fn head(&self) -> Result<LedgerHead, LedgerError> {
        self.call(|db| db.head()).await
    }

    /// Verifies the chain. An `Err(LedgerError::ChainBroken)` means tampering or corruption.
    pub async fn verify(&self, mode: VerifyMode) -> Result<ChainStatus, LedgerError> {
        let job = move |db: &mut LedgerDb| {
            db.holds()?;
            db.verify(mode)
        };
        match mode {
            VerifyMode::Full => self.call_read(job).await,
            VerifyMode::Incremental => self.call(job).await,
        }
    }

    /// Full verification; returns the number of events.
    pub async fn verify_hash_chain(&self) -> Result<u64, LedgerError> {
        // Startup must warm the writer's verified balances for the first admission.
        // Online admin scans use verify(Full) on the independent reader.
        self.call(|db| {
            db.snapshot(|db| {
                db.holds()?;
                Ok(db.verify(VerifyMode::Full)?.event_count)
            })
        })
        .await
    }
}

/// Exclusive lock on `<ledger>.lock`, shared by every ledger this process opens on that file.
pub(crate) struct LedgerLock {
    _file: std::fs::File,
}

/// Locks held by this process, by canonical lock-file path.
static LOCKS: LazyLock<Mutex<BTreeMap<PathBuf, Weak<LedgerLock>>>> = LazyLock::new(Mutex::default);

impl LedgerLock {
    fn acquire(ledger_path: &Path) -> Result<Arc<Self>, LedgerError> {
        let mut name = ledger_path.as_os_str().to_os_string();
        name.push(".lock");
        let path = PathBuf::from(name);
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)?;
        let canonical = std::fs::canonicalize(&path)?;
        let mut locks = LOCKS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(held) = locks.get(&canonical).and_then(Weak::upgrade) {
            return Ok(held);
        }
        match file.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => {
                return Err(LedgerError::Locked(path.display().to_string()));
            }
            Err(std::fs::TryLockError::Error(err)) => return Err(err.into()),
        }
        {
            use std::io::Write as _;
            let mut f = &file;
            let _ = f.set_len(0);
            let _ = writeln!(f, "{}", std::process::id());
        }
        let lock = Arc::new(Self { _file: file });
        locks.retain(|_, held| held.strong_count() > 0);
        locks.insert(canonical, Arc::downgrade(&lock));
        Ok(lock)
    }
}

fn open_read_only_connection(path: &Path) -> Result<Connection, LedgerError> {
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    conn.execute_batch("PRAGMA busy_timeout = 5000;")?;
    Ok(conn)
}

fn spawn_worker(
    name: &str,
    db: LedgerDb,
    mut rx: mpsc::Receiver<Job>,
    lock: Option<Arc<LedgerLock>>,
) -> Result<(), LedgerError> {
    std::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            let mut db = db;
            while let Some(job) = rx.blocking_recv() {
                job(&mut db);
            }
            drop(db);
            drop(lock);
        })?;
    Ok(())
}

/// Order-independent digest of the pending reservations: their count and the XOR of a keyed PRF
/// of each one. The PRF values are never stored, so the digest cannot be steered without the key.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct PendingDigest {
    count: u64,
    xor: [u8; 32],
}

impl PendingDigest {
    fn toggle(&mut self, key: &hmac::Key, key_id: &str, request_id: &str, amount: u64) {
        let term = hmac::sign(
            key,
            serde_json::json!(["connectllm-pending-digest-v1", key_id, request_id, amount])
                .to_string()
                .as_bytes(),
        );
        for (acc, byte) in self.xor.iter_mut().zip(term.as_ref()) {
            *acc ^= byte;
        }
    }

    fn insert(&mut self, key: &hmac::Key, key_id: &str, request_id: &str, amount: u64) {
        self.toggle(key, key_id, request_id, amount);
        self.count += 1;
    }

    fn remove(&mut self, key: &hmac::Key, key_id: &str, request_id: &str, amount: u64) {
        self.toggle(key, key_id, request_id, amount);
        self.count = self.count.saturating_sub(1);
    }
}

/// The head row as this connection last wrote or verified it.
#[derive(Debug, Clone)]
struct HeadState {
    seq: u64,
    hash: String,
    mac: String,
    pending: PendingDigest,
}

struct LedgerDb {
    conn: Connection,
    key: hmac::Key,
    /// Newest (seq, hash) that a previous verification confirmed.
    verified: Option<(u64, String)>,
    balances: BTreeMap<String, u64>,
    /// Head and pending digest after this connection's last write or check. A write whose head
    /// row still matches reuses it instead of re-reading every pending reservation.
    state: Option<HeadState>,
}

impl LedgerDb {
    fn init(mut conn: Connection, key: LedgerKey) -> Result<Self, LedgerError> {
        let version: i64 = conn.query_row("PRAGMA user_version", [], |row| row.get(0))?;
        let table_count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'",
            [],
            |row| row.get(0),
        )?;
        let hmac_key = hmac::Key::new(hmac::HMAC_SHA256, &key.0);
        let fresh = version == 0 && table_count == 0;
        if fresh {
            conn.execute_batch(&format!(
                "BEGIN;
                CREATE TABLE audit_events (
                    id INTEGER PRIMARY KEY,
                    timestamp_ms INTEGER NOT NULL,
                    request_id TEXT NOT NULL,
                    key_id TEXT NOT NULL,
                    ingress_dialect TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    model TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    cached_input_tokens INTEGER NOT NULL,
                    reasoning_tokens INTEGER NOT NULL,
                    cost_microdollars INTEGER NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    status INTEGER NOT NULL,
                    zdr INTEGER NOT NULL,
                    passthrough INTEGER NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                );
                CREATE INDEX audit_events_key_id ON audit_events(key_id);
                CREATE TRIGGER audit_events_no_update BEFORE UPDATE ON audit_events
                BEGIN SELECT RAISE(ABORT, 'audit_events is append-only'); END;
                CREATE TRIGGER audit_events_no_delete BEFORE DELETE ON audit_events
                BEGIN SELECT RAISE(ABORT, 'audit_events is append-only'); END;
                CREATE TABLE ledger_head (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    seq INTEGER NOT NULL,
                    entry_hash TEXT NOT NULL,
                    mac TEXT NOT NULL
                );
                INSERT INTO ledger_head (singleton, seq, entry_hash, mac) VALUES (1, 0, '{GENESIS_HASH}', '{}');
                PRAGMA user_version = 2;
                COMMIT;",
                head_mac(&hmac_key, 0, GENESIS_HASH)
            ))?;
        } else if !(2..=LEDGER_SCHEMA_VERSION).contains(&version) {
            return Err(LedgerError::Schema(format!(
                "unsupported ledger schema version {version} (this build reads version {LEDGER_SCHEMA_VERSION}); \
                 move the old ledger aside and start a new one"
            )));
        }
        let version = if fresh { 2 } else { version };
        if version != LEDGER_SCHEMA_VERSION {
            let tx = conn.transaction()?;
            if version < 4 {
                let (seq, hash, mac) = read_head_row(&tx)?;
                if version == 2 {
                    if mac != head_mac(&hmac_key, seq, &hash) {
                        return Err(LedgerError::ChainBroken("invalid v2 ledger head".into()));
                    }
                    tx.execute_batch("ALTER TABLE audit_events ADD COLUMN usage_source TEXT;
                    CREATE TABLE pending_spend(key_id TEXT NOT NULL,request_id TEXT PRIMARY KEY,amount INTEGER NOT NULL,mac TEXT NOT NULL);")?;
                } else if mac != legacy_state_mac_v3(&tx, &hmac_key, seq, &hash)? {
                    return Err(LedgerError::ChainBroken("invalid v3 ledger head".into()));
                }
                let (pending, _) = scan_pending(&tx, &hmac_key)?;
                tx.execute(
                    "UPDATE ledger_head SET mac=?1 WHERE singleton=1",
                    [state_mac(&hmac_key, seq, &hash, &pending)],
                )?;
            }
            // Version 5 adds the background responses; the head is checked after the upgrade.
            tx.execute_batch(BACKGROUND_TABLE)?;
            tx.execute_batch(&format!("PRAGMA user_version={LEDGER_SCHEMA_VERSION};"))?;
            tx.commit()?;
        }
        let mut db = Self::reader(conn, &key);
        // Fails when the head row was written under a different key.
        db.head()?;
        Ok(db)
    }

    /// A handle on an initialized ledger, for the read-only connection.
    fn reader(conn: Connection, key: &LedgerKey) -> Self {
        Self {
            conn,
            key: hmac::Key::new(hmac::HMAC_SHA256, &key.0),
            verified: None,
            balances: BTreeMap::new(),
            state: None,
        }
    }

    /// Runs `f` inside one read transaction, so every query sees the same committed state.
    fn snapshot<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, LedgerError>,
    ) -> Result<T, LedgerError> {
        if !self.conn.is_autocommit() {
            return f(self);
        }
        self.conn.execute_batch("BEGIN DEFERRED")?;
        let result = f(self);
        let end = if result.is_ok() { "COMMIT" } else { "ROLLBACK" };
        let ended = self.conn.execute_batch(end);
        let value = result?;
        ended?;
        Ok(value)
    }

    /// Reads the head row and checks its MAC against every pending reservation.
    fn head(&mut self) -> Result<LedgerHead, LedgerError> {
        let state = verified_state(&self.conn, &self.key)?;
        let head = LedgerHead {
            seq: state.seq,
            entry_hash: state.hash.clone(),
        };
        self.state = Some(state);
        Ok(head)
    }

    fn update_hold(&mut self, key: &str, id: &str, amount: Option<u64>) -> Result<(), LedgerError> {
        let Self {
            conn,
            key: mac_key,
            state,
            ..
        } = self;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut next = current_state(&tx, mac_key, state)?;
        if let Some(amount) = amount {
            tx.execute(
                "INSERT INTO pending_spend(key_id,request_id,amount,mac) VALUES(?1,?2,?3,?4)",
                params![key, id, signed(amount)?, hold_mac(mac_key, key, id, amount)],
            )?;
            next.pending.insert(mac_key, key, id, amount);
        } else if let Some(amount) = retire_hold(&tx, mac_key, key, id)? {
            next.pending.remove(mac_key, key, id, amount);
        }
        next.mac = state_mac(mac_key, next.seq, &next.hash, &next.pending);
        tx.execute(
            "UPDATE ledger_head SET mac=?1 WHERE singleton=1",
            [&next.mac],
        )?;
        tx.commit()?;
        *state = Some(next);
        Ok(())
    }

    fn holds(&self) -> Result<Vec<PendingSpend>, LedgerError> {
        Ok(scan_pending(&self.conn, &self.key)?.1)
    }

    fn append(&mut self, entry: &AuditEntry) -> Result<String, LedgerError> {
        Ok(self
            .append_with(entry, false, None)?
            .expect("an event without a background write is always appended"))
    }

    /// Appends `entry` and applies `background` in one transaction. Returns `None` when a
    /// [`BackgroundWrite::Settle`] wrote no event.
    fn append_with(
        &mut self,
        entry: &AuditEntry,
        require_hold: bool,
        background: Option<&BackgroundWrite>,
    ) -> Result<Option<String>, LedgerError> {
        Ok(self
            .append_billed(entry, require_hold, background, &mut HoldChange::default())?
            .map(|(hash, _)| hash))
    }

    /// [`append_with`](Self::append_with), also returning the event as written: for a
    /// background response, only the usage and cost its record did not hold yet.
    fn append_billed(
        &mut self,
        entry: &AuditEntry,
        require_hold: bool,
        background: Option<&BackgroundWrite>,
        change: &mut HoldChange,
    ) -> Result<Option<(String, AuditEntry)>, LedgerError> {
        let Self {
            conn,
            key: mac_key,
            state,
            ..
        } = self;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut entry = entry.clone();
        let mut next = current_state(&tx, mac_key, state)?;
        let mut pending_response = None;
        match background {
            Some(BackgroundWrite::Remember(record)) => {
                let mut record = record.clone();
                if !record.settled {
                    pending_response = Some(record.id.clone());
                }
                record.billed = Billed::of(&entry);
                insert_background(&tx, mac_key, &record, BACKGROUND_MAX_RECORDS)?;
            }
            Some(BackgroundWrite::Stream { id, r#final }) => {
                if let Some(left) = bill_background(&tx, mac_key, id, &entry, *r#final)? {
                    if !r#final && read_background(&tx, mac_key, id)?.is_some_and(|r| !r.settled) {
                        pending_response = Some(id.clone());
                    }
                    left.apply_to(&mut entry);
                }
            }
            Some(BackgroundWrite::Settle(id)) => {
                let hold_id = format!("{BACKGROUND_HOLD}{id}");
                if let Some(amount) = retire_hold(&tx, mac_key, &entry.key_id, &hold_id)? {
                    next.pending
                        .remove(mac_key, &entry.key_id, &hold_id, amount);
                    change.released = amount;
                }
                match bill_background(&tx, mac_key, id, &entry, true)? {
                    Some(left) if !left.is_zero() || change.released > 0 => {
                        left.apply_to(&mut entry)
                    }
                    Some(_) => {
                        // Settled with nothing left to bill: keep the mark, write no event.
                        tx.commit()?;
                        return Ok(None);
                    }
                    None => return Ok(None),
                }
            }
            // A reconciled hold of a stream that submitted a background response.
            None if require_hold => {
                if let Some(id) = entry.request_id.strip_prefix(BACKGROUND_HOLD) {
                    // Offline resolution supplies cumulative provider totals, like retrieval.
                    if let Some(left) = bill_background(&tx, mac_key, id, &entry, true)? {
                        left.apply_to(&mut entry);
                    }
                } else if let Some(id) = background_of_stream(&tx, &entry.request_id)?
                    && let Some(left) = bill_background(&tx, mac_key, &id, &entry, false)?
                {
                    left.apply_to(&mut entry);
                }
            }
            None => {}
        }
        let entry = &entry;
        let seq = next.seq + 1;
        let entry_hash = entry_mac(mac_key, seq, &next.hash, entry);
        tx.execute(
            "INSERT INTO audit_events (
                id, timestamp_ms, request_id, key_id, ingress_dialect, endpoint, model,
                input_tokens, output_tokens, cached_input_tokens, reasoning_tokens,
                cost_microdollars, latency_ms, status, zdr, passthrough, prev_hash, entry_hash, usage_source
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19)",
            params![
                signed(seq)?,
                signed(entry.timestamp_ms)?,
                entry.request_id,
                entry.key_id,
                entry.ingress_dialect,
                entry.endpoint,
                entry.model,
                signed(entry.input_tokens)?,
                signed(entry.output_tokens)?,
                signed(entry.cached_input_tokens)?,
                signed(entry.reasoning_tokens)?,
                signed(entry.cost_microdollars)?,
                signed(entry.latency_ms)?,
                i64::from(entry.status),
                i64::from(entry.zdr),
                i64::from(entry.passthrough),
                next.hash,
                entry_hash,entry.usage_source,
            ],
        )?;
        match retire_hold(&tx, mac_key, &entry.key_id, &entry.request_id)? {
            Some(amount) => {
                next.pending
                    .remove(mac_key, &entry.key_id, &entry.request_id, amount);
                if let Some(id) = pending_response {
                    let held = amount.saturating_sub(entry.cost_microdollars);
                    if held > 0 {
                        let key = &entry.key_id;
                        let request = format!("{BACKGROUND_HOLD}{id}");
                        tx.execute("INSERT INTO pending_spend(key_id,request_id,amount,mac) VALUES(?1,?2,?3,?4)",
                            params![key,request,signed(held)?,hold_mac(mac_key,key,&request,held)])?;
                        next.pending.insert(mac_key, key, &request, held);
                        change.retained = held;
                    }
                }
            }
            None if require_hold => return Err(LedgerError::NoReservation),
            None => {}
        }
        next.seq = seq;
        next.hash.clone_from(&entry_hash);
        next.mac = state_mac(mac_key, seq, &entry_hash, &next.pending);
        tx.execute(
            "UPDATE ledger_head SET seq = ?1, entry_hash = ?2, mac = ?3 WHERE singleton = 1",
            params![signed(seq)?, entry_hash, next.mac],
        )?;
        tx.commit()?;
        *state = Some(next);
        Ok(Some((entry_hash, entry.clone())))
    }

    fn verify(&mut self, mode: VerifyMode) -> Result<ChainStatus, LedgerError> {
        let head = self.head()?;
        if self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM audit_events WHERE id<=0)",
            [],
            |r| r.get::<_, bool>(0),
        )? {
            return Err(LedgerError::ChainBroken("invalid event id".into()));
        }
        let mut delta = BTreeMap::<String, u64>::new();
        let (start_seq, start_hash) = match (&self.verified, mode) {
            (Some((seq, hash)), VerifyMode::Incremental) => (*seq, hash.clone()),
            _ => (0, GENESIS_HASH.to_string()),
        };
        let mut stmt = self.conn.prepare(
            "SELECT id, timestamp_ms, request_id, key_id, ingress_dialect, endpoint, model,
                    input_tokens, output_tokens, cached_input_tokens, reasoning_tokens,
                    cost_microdollars, latency_ms, status, zdr, passthrough, prev_hash, entry_hash, usage_source
             FROM audit_events WHERE id > ?1 ORDER BY id ASC",
        )?;
        let rows = stmt.query_map(params![start_seq as i64], |row| {
            let id: i64 = row.get(0)?;
            if !matches!(row.get::<_, i64>(14)?, 0 | 1) || !matches!(row.get::<_, i64>(15)?, 0 | 1)
            {
                return Err(rusqlite::Error::InvalidQuery);
            }
            let entry = AuditEntry {
                timestamp_ms: unsigned(row.get(1)?)?,
                request_id: row.get(2)?,
                key_id: row.get(3)?,
                ingress_dialect: row.get(4)?,
                usage_source: row.get(18)?,
                endpoint: row.get(5)?,
                model: row.get(6)?,
                input_tokens: unsigned(row.get(7)?)?,
                output_tokens: unsigned(row.get(8)?)?,
                cached_input_tokens: unsigned(row.get(9)?)?,
                reasoning_tokens: unsigned(row.get(10)?)?,
                cost_microdollars: unsigned(row.get(11)?)?,
                latency_ms: unsigned(row.get(12)?)?,
                status: row.get(13)?,
                zdr: row.get::<_, i64>(14)? != 0,
                passthrough: row.get::<_, i64>(15)? != 0,
            };
            let prev_hash: String = row.get(16)?;
            let entry_hash: String = row.get(17)?;
            Ok((id, entry, prev_hash, entry_hash))
        })?;

        let mut expected_seq = start_seq;
        let mut expected_prev = start_hash;
        let mut checked = 0u64;
        for row in rows {
            let (id, entry, prev_hash, entry_hash) =
                row.map_err(|_| LedgerError::ChainBroken("invalid event encoding".into()))?;
            expected_seq += 1;
            if id != expected_seq as i64 {
                return Err(LedgerError::ChainBroken(format!(
                    "expected event {expected_seq}, found event {id}"
                )));
            }
            if prev_hash != expected_prev {
                return Err(LedgerError::ChainBroken(format!(
                    "event {id} does not link to the event before it"
                )));
            }
            if entry_mac(&self.key, expected_seq, &prev_hash, &entry) != entry_hash {
                return Err(LedgerError::ChainBroken(format!(
                    "event {id} does not match its MAC"
                )));
            }
            let total = delta.entry(entry.key_id).or_default();
            *total = total.saturating_add(entry.cost_microdollars);
            expected_prev = entry_hash;
            checked += 1;
        }
        drop(stmt);
        if expected_seq != head.seq || expected_prev != head.entry_hash {
            return Err(LedgerError::ChainBroken(format!(
                "the head records {} events but the chain ends at event {expected_seq}",
                head.seq
            )));
        }
        if start_seq == 0 {
            self.balances.clear();
        }
        for (key, cost) in delta {
            let total = self.balances.entry(key).or_default();
            *total = total.saturating_add(cost);
        }
        self.verified = Some((head.seq, head.entry_hash.clone()));
        Ok(ChainStatus {
            event_count: head.seq,
            newly_verified: checked,
            head,
        })
    }
}

fn signed(n: u64) -> Result<i64, LedgerError> {
    i64::try_from(n).map_err(|_| LedgerError::Schema("value outside SQLite integer range".into()))
}
fn unsigned(n: i64) -> rusqlite::Result<u64> {
    u64::try_from(n).map_err(|_| rusqlite::Error::InvalidQuery)
}
/// The `(seq, entry_hash, mac)` of the head row, unverified.
fn read_head_row(conn: &Connection) -> Result<(u64, String, String), LedgerError> {
    let (seq, hash, mac): (i64, String, String) = conn
        .query_row(
            "SELECT seq, entry_hash, mac FROM ledger_head WHERE singleton = 1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()?
        .ok_or_else(|| LedgerError::ChainBroken("ledger head row is missing".into()))?;
    let seq = u64::try_from(seq)
        .map_err(|_| LedgerError::ChainBroken("ledger head has a negative sequence".into()))?;
    Ok((seq, hash, mac))
}

/// Every pending reservation, each checked against its own MAC, and their digest.
fn scan_pending(
    conn: &Connection,
    key: &hmac::Key,
) -> Result<(PendingDigest, Vec<PendingSpend>), LedgerError> {
    let mut stmt =
        conn.prepare("SELECT key_id,request_id,amount,mac FROM pending_spend ORDER BY request_id")?;
    let mut rows = stmt.query([])?;
    let mut digest = PendingDigest::default();
    let mut holds = Vec::new();
    while let Some(row) = rows.next()? {
        let key_id: String = row.get(0)?;
        let request_id: String = row.get(1)?;
        let amount = unsigned(row.get(2)?)?;
        if hold_mac(key, &key_id, &request_id, amount) != row.get::<_, String>(3)? {
            return Err(LedgerError::ChainBroken("invalid pending estimate".into()));
        }
        digest.insert(key, &key_id, &request_id, amount);
        holds.push(PendingSpend {
            key_id,
            request_id,
            estimated_microdollars: amount,
        });
    }
    Ok((digest, holds))
}

/// The head row and pending digest, re-derived from the table and checked against the head MAC.
fn verified_state(conn: &Connection, key: &hmac::Key) -> Result<HeadState, LedgerError> {
    let (seq, hash, mac) = read_head_row(conn)?;
    let (pending, _) = scan_pending(conn, key)?;
    if state_mac(key, seq, &hash, &pending) != mac {
        return Err(LedgerError::ChainBroken(
            "ledger head MAC does not match (wrong key, or the head or a pending estimate was edited)"
                .into(),
        ));
    }
    Ok(HeadState {
        seq,
        hash,
        mac,
        pending,
    })
}

/// The state to extend. Reuses the cached digest while the head row is the one this connection
/// last wrote or verified (constant time); otherwise, after another writer or on first use,
/// re-derives and verifies it from the table.
fn current_state(
    conn: &Connection,
    key: &hmac::Key,
    cached: &mut Option<HeadState>,
) -> Result<HeadState, LedgerError> {
    let (seq, hash, mac) = read_head_row(conn)?;
    if let Some(state) = cached.as_ref()
        && state.seq == seq
        && state.hash == hash
        && state.mac == mac
    {
        return Ok(state.clone());
    }
    let state = verified_state(conn, key).map_err(|err| match err {
        LedgerError::ChainBroken(_) => LedgerError::ChainBroken(
            "ledger head MAC does not match; refusing to extend the chain".into(),
        ),
        other => other,
    })?;
    *cached = Some(state.clone());
    Ok(state)
}

/// Deletes one reservation and returns its amount after checking its MAC.
fn retire_hold(
    conn: &Connection,
    key: &hmac::Key,
    key_id: &str,
    request_id: &str,
) -> Result<Option<u64>, LedgerError> {
    let Some((amount, mac)) = conn
        .query_row(
            "DELETE FROM pending_spend WHERE key_id=?1 AND request_id=?2 RETURNING amount, mac",
            params![key_id, request_id],
            |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)),
        )
        .optional()?
    else {
        return Ok(None);
    };
    let amount = unsigned(amount)?;
    if hold_mac(key, key_id, request_id, amount) != mac {
        return Err(LedgerError::ChainBroken("invalid pending estimate".into()));
    }
    Ok(Some(amount))
}

/// Inserts (or replaces) a background record and drops the oldest past the retention limits:
/// older than [`BACKGROUND_MAX_AGE_MS`] before it, or more than `max_records` in all.
fn insert_background(
    conn: &Connection,
    key: &hmac::Key,
    record: &BackgroundRecord,
    max_records: u64,
) -> Result<(), LedgerError> {
    if conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM pending_spend WHERE request_id='background:' || ?1)",
        [&record.id],
        |row| row.get::<_, bool>(0),
    )? {
        return Err(LedgerError::Schema(
            "duplicate outstanding response id".into(),
        ));
    }
    conn.execute(
        "INSERT OR REPLACE INTO background_responses
            (id, owner, endpoint, model, billed_input, billed_output, billed_cached,
             billed_reasoning, billed_cost, settled, created_ms, stream_request, mac)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
        params![
            record.id,
            record.owner,
            record.endpoint,
            record.model,
            signed(record.billed.input_tokens)?,
            signed(record.billed.output_tokens)?,
            signed(record.billed.cached_input_tokens)?,
            signed(record.billed.reasoning_tokens)?,
            signed(record.billed.cost_microdollars)?,
            i64::from(record.settled),
            signed(record.created_ms)?,
            record.stream_request,
            background_mac(key, record),
        ],
    )?;
    let cutoff = record.created_ms.saturating_sub(BACKGROUND_MAX_AGE_MS);
    conn.execute(
        "DELETE FROM background_responses WHERE created_ms < ?1 AND NOT EXISTS
         (SELECT 1 FROM pending_spend WHERE request_id = 'background:' || background_responses.id OR request_id = background_responses.stream_request)",
        [signed(cutoff)?],
    )?;
    conn.execute(
        "DELETE FROM background_responses WHERE id IN (
            SELECT id FROM background_responses WHERE NOT EXISTS
            (SELECT 1 FROM pending_spend WHERE request_id = 'background:' || background_responses.id OR request_id = background_responses.stream_request)
            ORDER BY created_ms DESC, rowid DESC
            LIMIT -1 OFFSET ?1)",
        [signed(max_records)?],
    )?;
    Ok(())
}

/// The background record `id`, checked against its MAC.
fn read_background(
    conn: &Connection,
    key: &hmac::Key,
    id: &str,
) -> Result<Option<BackgroundRecord>, LedgerError> {
    let Some((record, mac)) = conn
        .query_row(
            "SELECT owner, endpoint, model, billed_input, billed_output, billed_cached,
                    billed_reasoning, billed_cost, settled, created_ms, stream_request, mac
             FROM background_responses WHERE id = ?1",
            [id],
            |row| {
                Ok((
                    BackgroundRecord {
                        id: id.to_owned(),
                        owner: row.get(0)?,
                        endpoint: row.get(1)?,
                        model: row.get(2)?,
                        billed: Billed {
                            input_tokens: unsigned(row.get(3)?)?,
                            output_tokens: unsigned(row.get(4)?)?,
                            cached_input_tokens: unsigned(row.get(5)?)?,
                            reasoning_tokens: unsigned(row.get(6)?)?,
                            cost_microdollars: unsigned(row.get(7)?)?,
                        },
                        settled: row.get::<_, i64>(8)? != 0,
                        created_ms: unsigned(row.get(9)?)?,
                        stream_request: row.get(10)?,
                    },
                    row.get::<_, String>(11)?,
                ))
            },
        )
        .optional()?
    else {
        return Ok(None);
    };
    if background_mac(key, &record) != mac {
        return Err(LedgerError::ChainBroken(
            "invalid background response record".into(),
        ));
    }
    Ok(Some(record))
}

/// The background response the stream with gateway request id `request_id` submitted, if
/// the ledger keeps it. The record's MAC, which covers the link, is checked when it is billed.
fn background_of_stream(
    conn: &Connection,
    request_id: &str,
) -> Result<Option<String>, LedgerError> {
    Ok(conn
        .query_row(
            "SELECT id FROM background_responses WHERE stream_request = ?1",
            [request_id],
            |row| row.get(0),
        )
        .optional()?)
}

/// Bills `entry`, everything known to have been spent on the background response `id`,
/// against its record. Returns what is left to bill and adds it to the record, marking the
/// record settled when `settle` is true. A settled record has nothing left. Returns `None`,
/// changing nothing, when the record is unknown.
fn bill_background(
    conn: &Connection,
    key: &hmac::Key,
    id: &str,
    entry: &AuditEntry,
    settle: bool,
) -> Result<Option<Billed>, LedgerError> {
    let Some(mut record) = read_background(conn, key, id)? else {
        return Ok(None);
    };
    if record.settled {
        return Ok(Some(Billed::default()));
    }
    let total = Billed::of(entry);
    let left = record.billed.left_of(total);
    record.billed = record.billed.max(total);
    record.settled = settle;
    conn.execute(
        "UPDATE background_responses SET billed_input = ?2, billed_output = ?3,
            billed_cached = ?4, billed_reasoning = ?5, billed_cost = ?6, settled = ?7, mac = ?8
         WHERE id = ?1",
        params![
            id,
            signed(record.billed.input_tokens)?,
            signed(record.billed.output_tokens)?,
            signed(record.billed.cached_input_tokens)?,
            signed(record.billed.reasoning_tokens)?,
            signed(record.billed.cost_microdollars)?,
            i64::from(record.settled),
            background_mac(key, &record),
        ],
    )?;
    Ok(Some(left))
}

fn background_mac(key: &hmac::Key, record: &BackgroundRecord) -> String {
    mac_hex(
        key,
        serde_json::json!([
            "connectllm-background-v1",
            record.id,
            record.owner,
            record.endpoint,
            record.model,
            record.billed.input_tokens,
            record.billed.output_tokens,
            record.billed.cached_input_tokens,
            record.billed.reasoning_tokens,
            record.billed.cost_microdollars,
            record.settled,
            record.created_ms,
            record.stream_request
        ])
        .to_string()
        .as_bytes(),
    )
}

/// MAC of the head: the newest event and the digest of the pending reservations.
fn state_mac(key: &hmac::Key, seq: u64, hash: &str, pending: &PendingDigest) -> String {
    let mut ctx = hmac::Context::with_key(key);
    ctx.update(b"connectllm-ledger-state-v4");
    ctx.update(&seq.to_be_bytes());
    ctx.update(&(hash.len() as u64).to_be_bytes());
    ctx.update(hash.as_bytes());
    ctx.update(&pending.count.to_be_bytes());
    ctx.update(&pending.xor);
    crate::auth::hex_encode(ctx.sign().as_ref())
}

/// The schema v3 head MAC, over every pending MAC in order. Read only to upgrade v3 ledgers.
fn legacy_state_mac_v3(
    conn: &Connection,
    key: &hmac::Key,
    seq: u64,
    hash: &str,
) -> Result<String, LedgerError> {
    let mut ctx = hmac::Context::with_key(key);
    ctx.update(b"connectllm-ledger-state-v3");
    ctx.update(&seq.to_be_bytes());
    ctx.update(hash.as_bytes());
    let mut stmt = conn.prepare("SELECT mac FROM pending_spend ORDER BY request_id")?;
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        let mac: String = row.get(0)?;
        if mac.len() != 64 {
            return Err(LedgerError::ChainBroken("malformed reservation MAC".into()));
        }
        ctx.update(mac.as_bytes());
    }
    Ok(crate::auth::hex_encode(ctx.sign().as_ref()))
}

fn hold_mac(key: &hmac::Key, id: &str, req: &str, amount: u64) -> String {
    mac_hex(
        key,
        serde_json::json!(["connectllm-pending-v1", id, req, amount])
            .to_string()
            .as_bytes(),
    )
}

fn mac_hex(key: &hmac::Key, data: &[u8]) -> String {
    crate::auth::hex_encode(hmac::sign(key, data).as_ref())
}

fn head_mac(key: &hmac::Key, seq: u64, entry_hash: &str) -> String {
    let canonical = serde_json::to_vec(&serde_json::json!([
        "connectllm-ledger-head-v2",
        seq,
        entry_hash
    ]))
    .unwrap_or_default();
    mac_hex(key, &canonical)
}

fn entry_mac(key: &hmac::Key, seq: u64, prev_hash: &str, entry: &AuditEntry) -> String {
    let canonical = serde_json::to_vec(&serde_json::json!([
        "connectllm-ledger-event-v2",
        seq,
        prev_hash,
        entry.timestamp_ms,
        entry.request_id,
        entry.key_id,
        entry.ingress_dialect,
        entry.endpoint,
        entry.model,
        entry.input_tokens,
        entry.output_tokens,
        entry.cached_input_tokens,
        entry.reasoning_tokens,
        entry.cost_microdollars,
        entry.latency_ms,
        entry.status,
        entry.zdr,
        entry.passthrough
    ]))
    .unwrap_or_default();
    if let Some(source) = &entry.usage_source {
        let mut ctx = hmac::Context::with_key(key);
        ctx.update(b"connectllm-event-v3");
        ctx.update(&canonical);
        ctx.update(source.as_bytes());
        return crate::auth::hex_encode(ctx.sign().as_ref());
    }
    mac_hex(key, &canonical)
}

#[cfg(test)]
mod recovery_tests {
    use super::*;

    fn key() -> LedgerKey {
        LedgerKey::from_bytes(&[11; 32]).unwrap()
    }

    fn background(id: &str, created_ms: u64) -> BackgroundRecord {
        BackgroundRecord {
            id: id.into(),
            owner: Some("alice".into()),
            endpoint: "oai".into(),
            model: "gpt".into(),
            billed: Billed::default(),
            settled: false,
            created_ms,
            stream_request: None,
        }
    }

    /// An event for `alice` with these token counts and cost.
    fn usage(request_id: &str, input: u64, output: u64, cost: u64) -> AuditEntry {
        AuditEntry {
            request_id: request_id.into(),
            key_id: "alice".into(),
            input_tokens: input,
            output_tokens: output,
            cost_microdollars: cost,
            ..Default::default()
        }
    }

    /// The events of the ledger as (request id, input, output, cost).
    fn events(db: &LedgerDb) -> Vec<(String, u64, u64, u64)> {
        db.conn
            .prepare(
                "SELECT request_id, input_tokens, output_tokens, cost_microdollars
                 FROM audit_events ORDER BY id",
            )
            .unwrap()
            .query_map([], |row| {
                Ok((
                    row.get(0)?,
                    unsigned(row.get(1)?)?,
                    unsigned(row.get(2)?)?,
                    unsigned(row.get(3)?)?,
                ))
            })
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    }

    fn stream(id: &str, r#final: bool) -> BackgroundWrite {
        BackgroundWrite::Stream {
            id: id.into(),
            r#final,
        }
    }

    /// Whatever order the submitting stream and the follow-ups report a background response
    /// in, its usage is billed once; a restart between any two of them changes nothing.
    #[test]
    fn background_usage_is_billed_once_in_any_order() {
        let dir = std::env::temp_dir().join(format!("cllm_bg_order_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("l.db");
        let open = || LedgerDb::init(Connection::open(&path).unwrap(), key()).unwrap();
        let settle = |id: &str| BackgroundWrite::Settle(id.into());
        let mut db = open();
        for id in ["s1", "s2", "s3", "s4"] {
            insert_background(&db.conn, &db.key, &background(id, now()), 100).unwrap();
        }

        // The stream shows the final usage, then a follow-up sees it too.
        db.append_with(
            &usage("s1-stream", 1000, 500, 3000),
            false,
            Some(&stream("s1", true)),
        )
        .unwrap()
        .unwrap();
        drop(db);
        let mut db = open();
        assert!(
            db.append_with(
                &usage("s1-get", 1000, 500, 3000),
                false,
                Some(&settle("s1"))
            )
            .unwrap()
            .is_none()
        );

        // A follow-up settles first; the stream's own event then bills nothing, but is written.
        db.append_with(
            &usage("s2-get", 1000, 500, 3000),
            false,
            Some(&settle("s2")),
        )
        .unwrap()
        .unwrap();
        drop(db);
        let mut db = open();
        db.append_with(
            &usage("s2-stream", 1000, 500, 3000),
            false,
            Some(&stream("s2", true)),
        )
        .unwrap()
        .unwrap();

        // The client left the stream, which billed an estimate; the follow-up bills the rest.
        db.append_with(
            &usage("s3-left", 10, 100, 450),
            false,
            Some(&stream("s3", false)),
        )
        .unwrap()
        .unwrap();
        drop(db);
        let mut db = open();
        db.append_with(
            &usage("s3-get", 1000, 500, 3000),
            false,
            Some(&settle("s3")),
        )
        .unwrap()
        .unwrap();

        // Two follow-ups: only the first bills.
        db.append_with(&usage("s4-a", 1000, 500, 3000), false, Some(&settle("s4")))
            .unwrap()
            .unwrap();
        assert!(
            db.append_with(&usage("s4-b", 1000, 500, 3000), false, Some(&settle("s4")))
                .unwrap()
                .is_none()
        );

        assert_eq!(
            events(&db),
            [
                ("s1-stream".to_string(), 1000, 500, 3000),
                ("s2-get".into(), 1000, 500, 3000),
                ("s2-stream".into(), 0, 0, 0),
                ("s3-left".into(), 10, 100, 450),
                ("s3-get".into(), 990, 400, 2550),
                ("s4-a".into(), 1000, 500, 3000),
            ]
        );
        assert_eq!(db.verify(VerifyMode::Full).unwrap().event_count, 6);
        assert_eq!(db.balances.get("alice"), Some(&12_000));
        for id in ["s1", "s2", "s3", "s4"] {
            let record = read_background(&db.conn, &db.key, id).unwrap().unwrap();
            assert!(record.settled, "{id}");
            assert_eq!(record.billed.cost_microdollars, 3000, "{id}");
            assert_eq!(record.billed.output_tokens, 500, "{id}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Reconciling a stream's hold bills against the background response the stream
    /// submitted: nothing once a retrieval billed the final usage, and otherwise an amount the
    /// retrieval then does not bill again.
    #[test]
    fn reconciled_stream_holds_bill_against_their_background_response() {
        let mut db = LedgerDb::init(Connection::open_in_memory().unwrap(), key()).unwrap();
        for (id, request) in [("r1", "req-1"), ("r2", "req-2")] {
            let mut record = background(id, now());
            record.stream_request = Some(request.into());
            insert_background(&db.conn, &db.key, &record, 100).unwrap();
            db.update_hold("alice", request, Some(600)).unwrap();
        }
        let settle = |id: &str| BackgroundWrite::Settle(id.into());

        db.append_with(
            &usage("r1-get", 1000, 500, 3000),
            false,
            Some(&settle("r1")),
        )
        .unwrap()
        .unwrap();
        db.append_with(&usage("req-1", 10, 100, 458), true, None)
            .unwrap()
            .unwrap();

        db.append_with(&usage("req-2", 10, 100, 458), true, None)
            .unwrap()
            .unwrap();
        db.append_with(
            &usage("r2-get", 1000, 500, 3000),
            false,
            Some(&settle("r2")),
        )
        .unwrap()
        .unwrap();

        assert_eq!(
            events(&db),
            [
                ("r1-get".to_string(), 1000, 500, 3000),
                ("req-1".into(), 0, 0, 0),
                ("req-2".into(), 10, 100, 458),
                ("r2-get".into(), 990, 400, 2542),
            ]
        );
        assert!(db.holds().unwrap().is_empty());
        assert_eq!(db.verify(VerifyMode::Full).unwrap().event_count, 4);
        assert_eq!(db.balances.get("alice"), Some(&6_000));
    }

    /// An estimate above the final usage stands; a follow-up then bills only what the estimate
    /// did not cover. A stream whose record is unknown is billed in full.
    #[test]
    fn background_estimates_are_topped_up_never_lowered() {
        let mut db = LedgerDb::init(Connection::open_in_memory().unwrap(), key()).unwrap();
        insert_background(&db.conn, &db.key, &background("e", now()), 100).unwrap();
        db.append_with(
            &usage("left", 2000, 10, 1545),
            false,
            Some(&stream("e", false)),
        )
        .unwrap()
        .unwrap();
        db.append_with(
            &usage("get", 1000, 500, 3000),
            false,
            Some(&BackgroundWrite::Settle("e".into())),
        )
        .unwrap()
        .unwrap();
        db.append_with(
            &usage("lost", 5, 6, 7),
            false,
            Some(&stream("unknown", true)),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            events(&db),
            [
                ("left".to_string(), 2000, 10, 1545),
                ("get".into(), 0, 490, 1455),
                ("lost".into(), 5, 6, 7),
            ]
        );
    }

    fn billing(request_id: &str) -> AuditEntry {
        AuditEntry {
            request_id: request_id.into(),
            key_id: "alice".into(),
            cost_microdollars: 7,
            ..Default::default()
        }
    }

    /// A background record survives a reopen; its final usage is billed once, in the same
    /// transaction that marks it settled, and the mark survives a reopen too.
    #[test]
    fn background_records_survive_reopen_and_settle_once() {
        let dir = std::env::temp_dir().join(format!("cllm_bg_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("l.db");
        let open = || LedgerDb::init(Connection::open(&path).unwrap(), key()).unwrap();
        let mut db = open();
        let record = background("resp_1", now());
        let remember = BackgroundWrite::Remember(record.clone());
        db.append_with(&billing("submit"), false, Some(&remember))
            .unwrap()
            .unwrap();
        drop(db);

        let mut db = open();
        let mut submitted = record;
        submitted.billed.cost_microdollars = 7;
        assert_eq!(
            read_background(&db.conn, &db.key, "resp_1").unwrap(),
            Some(submitted)
        );
        let settle = BackgroundWrite::Settle("resp_1".into());
        // The final usage costs 20; the 7 billed at submission is not billed again.
        assert!(
            db.append_with(&usage("final", 0, 0, 20), false, Some(&settle))
                .unwrap()
                .is_some()
        );
        // A second settlement writes nothing: no event, no change.
        assert!(
            db.append_with(&billing("again"), false, Some(&settle))
                .unwrap()
                .is_none()
        );
        // An unknown response is never billed by a settlement.
        let unknown = BackgroundWrite::Settle("resp_x".into());
        assert!(
            db.append_with(&billing("x"), false, Some(&unknown))
                .unwrap()
                .is_none()
        );
        drop(db);

        let mut db = open();
        assert!(
            read_background(&db.conn, &db.key, "resp_1")
                .unwrap()
                .unwrap()
                .settled
        );
        assert!(
            db.append_with(&billing("after"), false, Some(&settle))
                .unwrap()
                .is_none()
        );
        assert_eq!(db.verify(VerifyMode::Full).unwrap().event_count, 2);
        assert_eq!(db.balances.get("alice"), Some(&20));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A failed event leaves no record behind, and a record that was edited is refused.
    #[test]
    fn background_records_are_atomic_with_their_event_and_tamper_evident() {
        let mut db = LedgerDb::init(Connection::open_in_memory().unwrap(), key()).unwrap();
        let entry = billing("dup");
        db.append(&entry).unwrap();
        db.conn
            .execute_batch("CREATE UNIQUE INDEX one_request ON audit_events(request_id)")
            .unwrap();
        let remember = BackgroundWrite::Remember(background("resp_2", now()));
        assert!(db.append_with(&entry, false, Some(&remember)).is_err());
        assert_eq!(read_background(&db.conn, &db.key, "resp_2").unwrap(), None);

        db.append_with(&billing("ok"), false, Some(&remember))
            .unwrap()
            .unwrap();
        db.conn
            .execute(
                "UPDATE background_responses SET owner = 'mallory' WHERE id = 'resp_2'",
                [],
            )
            .unwrap();
        assert!(matches!(
            read_background(&db.conn, &db.key, "resp_2"),
            Err(LedgerError::ChainBroken(_))
        ));
    }

    /// Adding a record drops those past the age limit and the oldest past the count limit.
    #[test]
    fn background_records_are_bounded_by_age_and_count() {
        let db = LedgerDb::init(Connection::open_in_memory().unwrap(), key()).unwrap();
        let t = now();
        insert_background(
            &db.conn,
            &db.key,
            &background("old", t - BACKGROUND_MAX_AGE_MS - 1),
            3,
        )
        .unwrap();
        for (n, id) in ["a", "b", "c", "d"].iter().enumerate() {
            insert_background(&db.conn, &db.key, &background(id, t + n as u64), 3).unwrap();
        }
        let ids: Vec<String> = db
            .conn
            .prepare("SELECT id FROM background_responses ORDER BY created_ms")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(ids, ["b", "c", "d"]);
    }

    /// A version 4 ledger gains the background table on open and keeps its chain.
    #[test]
    fn v4_ledgers_upgrade_to_background_records() {
        let mut db = LedgerDb::init(Connection::open_in_memory().unwrap(), key()).unwrap();
        db.append(&billing("before")).unwrap();
        db.conn
            .execute_batch("DROP TABLE background_responses; PRAGMA user_version=4;")
            .unwrap();
        let mut db = LedgerDb::init(db.conn, key()).unwrap();
        let version: i64 = db
            .conn
            .query_row("PRAGMA user_version", [], |row| row.get(0))
            .unwrap();
        assert_eq!(version, LEDGER_SCHEMA_VERSION);
        assert_eq!(db.verify(VerifyMode::Full).unwrap().event_count, 1);
        let remember = BackgroundWrite::Remember(background("resp_3", now()));
        db.append_with(&billing("after"), false, Some(&remember))
            .unwrap()
            .unwrap();
        assert!(
            read_background(&db.conn, &db.key, "resp_3")
                .unwrap()
                .is_some()
        );
    }

    fn now() -> u64 {
        crate::metering::now_ms()
    }

    #[test]
    fn pending_estimates_survive_reopen_and_settle_once() {
        let mut db = LedgerDb::init(Connection::open_in_memory().unwrap(), key()).unwrap();
        let mac = hold_mac(&db.key, "a", "req", 45);
        db.conn
            .execute("INSERT INTO pending_spend VALUES('a','req',45,?1)", [mac])
            .unwrap();
        let (pending, _) = scan_pending(&db.conn, &db.key).unwrap();
        let tag = state_mac(&db.key, 0, GENESIS_HASH, &pending);
        db.conn
            .execute("UPDATE ledger_head SET mac=?1", [tag])
            .unwrap();
        db = LedgerDb::init(db.conn, key()).unwrap();
        assert_eq!(db.holds().unwrap()[0].estimated_microdollars, 45);
        db.append(&AuditEntry {
            key_id: "a".into(),
            request_id: "req".into(),
            cost_microdollars: 17,
            usage_source: Some("reported".into()),
            ..Default::default()
        })
        .unwrap();
        db.verify(VerifyMode::Full).unwrap();
        assert!(db.holds().unwrap().is_empty());
        assert_eq!(db.balances["a"], 17);
    }

    #[tokio::test]
    async fn reconciliation_is_scoped_and_cannot_double_charge() {
        let ledger = AuditLedger::open_in_memory(key()).unwrap();
        ledger.hold("a".into(), "req".into(), 45).await.unwrap();
        let holds = ledger.pending_spend().await.unwrap();
        assert_eq!(holds[0].request_id, "req");
        let mut entry = AuditEntry {
            key_id: "b".into(),
            request_id: "req".into(),
            cost_microdollars: 17,
            usage_source: Some("reported".into()),
            ..Default::default()
        };
        assert!(matches!(
            ledger.reconcile_pending(entry.clone()).await,
            Err(LedgerError::NoReservation)
        ));
        assert_eq!(ledger.key_spent_microdollars("a").await.unwrap(), 45);
        entry.key_id = "a".into();
        ledger.reconcile_pending(entry.clone()).await.unwrap();
        assert!(matches!(
            ledger.reconcile_pending(entry).await,
            Err(LedgerError::NoReservation)
        ));
        assert!(ledger.pending_spend().await.unwrap().is_empty());
        assert_eq!(ledger.key_spent_microdollars("a").await.unwrap(), 17);
        assert_eq!(ledger.verify_hash_chain().await.unwrap(), 1);
        assert!(ledger.healthy());
    }

    #[tokio::test]
    async fn removing_pending_spend_breaks_the_head() {
        let ledger = AuditLedger::open_in_memory(key()).unwrap();
        ledger.hold("a".into(), "req".into(), 45).await.unwrap();
        assert_eq!(ledger.key_spent_microdollars("a").await.unwrap(), 45);
        ledger
            .call(|db| {
                db.conn.execute("DELETE FROM pending_spend", [])?;
                Ok(())
            })
            .await
            .unwrap();
        assert!(ledger.key_spent_microdollars("a").await.is_err());
        assert!(!ledger.healthy());
    }

    #[test]
    fn v3_ledgers_upgrade_with_their_pending_estimates() {
        let mut db = LedgerDb::init(Connection::open_in_memory().unwrap(), key()).unwrap();
        db.update_hold("a", "req", Some(45)).unwrap();
        let first = db
            .append(&AuditEntry {
                key_id: "b".into(),
                cost_microdollars: 9,
                ..Default::default()
            })
            .unwrap();
        // Rewrite the head as schema v3 signed it: over the ordered pending MACs.
        let legacy = legacy_state_mac_v3(&db.conn, &db.key, 1, &first).unwrap();
        db.conn
            .execute_batch(&format!(
                "UPDATE ledger_head SET mac='{legacy}'; PRAGMA user_version=3;"
            ))
            .unwrap();
        let mut db = LedgerDb::init(db.conn, key()).unwrap();
        assert_eq!(db.holds().unwrap()[0].estimated_microdollars, 45);
        db.verify(VerifyMode::Full).unwrap();
        db.append(&AuditEntry {
            key_id: "a".into(),
            request_id: "req".into(),
            cost_microdollars: 17,
            ..Default::default()
        })
        .unwrap();
        db.verify(VerifyMode::Full).unwrap();
        assert_eq!(db.balances["a"], 17);

        // A v3 head that does not verify is refused.
        db.conn
            .execute_batch("UPDATE ledger_head SET mac='00'; PRAGMA user_version=3;")
            .unwrap();
        assert!(matches!(
            LedgerDb::init(db.conn, key()),
            Err(LedgerError::ChainBroken(_))
        ));
    }

    #[test]
    fn pending_estimates_cannot_be_swapped_or_dropped_in_pairs() {
        let mut db = LedgerDb::init(Connection::open_in_memory().unwrap(), key()).unwrap();
        for (id, amount) in [("r1", 5), ("r2", 5), ("r3", 7)] {
            db.update_hold("a", id, Some(amount)).unwrap();
        }
        db.head().unwrap();
        // Dropping two equal-amount rows, or editing one, leaves the stored row MACs valid
        // but no longer matches the digest the head signs.
        db.conn
            .execute(
                "DELETE FROM pending_spend WHERE request_id IN ('r1','r2')",
                [],
            )
            .unwrap();
        assert!(matches!(db.head(), Err(LedgerError::ChainBroken(_))));
    }

    #[test]
    fn writes_reuse_the_verified_digest_and_notice_other_writers() {
        let mut db = LedgerDb::init(Connection::open_in_memory().unwrap(), key()).unwrap();
        db.update_hold("a", "r1", Some(5)).unwrap();
        let cached = db.state.clone().unwrap();
        db.update_hold("a", "r2", Some(6)).unwrap();
        assert_eq!(db.state.as_ref().unwrap().pending.count, 2);
        assert_ne!(db.state.as_ref().unwrap().mac, cached.mac);
        // Another writer moved the head: the next write re-derives the digest from the table.
        db.state = Some(cached);
        db.update_hold("a", "r3", Some(7)).unwrap();
        assert_eq!(db.state.as_ref().unwrap().pending.count, 3);
        db.head().unwrap();
        db.update_hold("a", "r2", None).unwrap();
        db.append(&AuditEntry {
            key_id: "a".into(),
            request_id: "r1".into(),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(db.holds().unwrap().len(), 1);
        db.verify(VerifyMode::Full).unwrap();
    }

    #[test]
    fn contention_and_per_call_failures_are_not_fatal() {
        assert!(!LedgerError::Busy.is_fatal());
        assert!(!LedgerError::NoReservation.is_fatal());
        let busy = rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_BUSY_SNAPSHOT),
            None,
        );
        assert!(LedgerError::Sqlite(busy).is_busy());
        let duplicate = rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_CONSTRAINT_PRIMARYKEY),
            None,
        );
        assert!(!LedgerError::Sqlite(duplicate).is_fatal());
        assert!(LedgerError::ChainBroken("x".into()).is_fatal());
        assert!(LedgerError::WriterGone.is_fatal());
    }

    #[tokio::test]
    async fn a_duplicate_reservation_fails_one_call_without_tripping_the_ledger() {
        let ledger = AuditLedger::open_in_memory(key()).unwrap();
        ledger.hold("a".into(), "req".into(), 45).await.unwrap();
        assert!(ledger.hold("a".into(), "req".into(), 45).await.is_err());
        assert!(ledger.healthy());
        ledger.hold("a".into(), "other".into(), 5).await.unwrap();
        assert_eq!(ledger.key_spent_microdollars("a").await.unwrap(), 50);
    }

    #[test]
    fn v2_migration_preserves_chain_and_spend() {
        let mut db = LedgerDb::init(Connection::open_in_memory().unwrap(), key()).unwrap();
        let original = db
            .append(&AuditEntry {
                key_id: "a".into(),
                cost_microdollars: 9,
                ..Default::default()
            })
            .unwrap();
        db.conn.execute_batch("DROP TABLE pending_spend; ALTER TABLE audit_events DROP COLUMN usage_source;PRAGMA user_version=2").unwrap();
        db.conn
            .execute(
                "UPDATE ledger_head SET mac=?1",
                [head_mac(&db.key, 1, &original)],
            )
            .unwrap();
        let mut db = LedgerDb::init(db.conn, key()).unwrap();
        assert_eq!(
            db.verify(VerifyMode::Full).unwrap().head.entry_hash,
            original
        );
        assert_eq!(db.balances["a"], 9);
    }
}

#[tokio::test]
async fn diligence_cancel_while_persisting_a_hold() {
    use crate::metering::{Meter, MeterPlan};
    use crate::otel::TraceContext;
    use crate::{GatewayState, VirtualKeyConfig, VirtualKeyStore};
    let secret = LedgerKey::generate().unwrap();
    let path = std::env::temp_dir().join(format!(
        "connectllm-{}-{}.sqlite",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let ledger = AuditLedger::open(&path, secret.clone()).unwrap();
    let mut key = VirtualKeyConfig::from_plaintext("tenant", "fixture");
    key.max_budget_microdollars = Some(75);
    let state = Arc::new(GatewayState::new(
        connectllm_engine::Client::builder().build(),
        VirtualKeyStore::new(vec![key.clone()]),
        ledger,
    ));
    let begin = |id: &str| {
        Meter::begin(
            &state,
            Some(key.clone()),
            id.to_owned(),
            TraceContext::from_headers(&http::HeaderMap::new()),
            MeterPlan {
                operation: "chat",
                dialect_label: "openai_chat",
                request_model: "gpt-5.4-mini".into(),
                endpoint_hint: "test".into(),
                input_estimate: 100,
                max_output_tokens: 0,
                all_free: false,
                free: false,
                passthrough: false,
                stream: false,
                mode: Default::default(),
            },
        )
    };
    // Overload before enqueue must refund both the reservation and the permit.
    let mut blocked = begin("blocked").await.unwrap();
    let saturate = || std::iter::from_fn(|| state.ledger.try_write_slot()).collect::<Vec<_>>();
    let permits = saturate();
    assert!(blocked.dispatched().await.is_err());
    drop(blocked);
    drop(permits);

    let mut first = begin("one").await.unwrap();
    // Keep the SQLite thread busy until the request future has been dropped.
    let pause_writer = || {
        let (release, wait) = std::sync::mpsc::channel();
        state
            .ledger
            .jobs
            .try_send(Box::new(move |_| {
                let _ = wait.recv_timeout(std::time::Duration::from_secs(5));
            }))
            .unwrap();
        release
    };
    let release = pause_writer();
    {
        let mut dispatch = Box::pin(first.dispatched());
        assert!(futures_util::poll!(&mut dispatch).is_pending());
    }
    drop(first);
    release.send(()).unwrap();
    state.ledger.flush().await.unwrap();
    let durable = state.ledger.key_spent_microdollars("tenant").await.unwrap();
    assert_eq!(durable, 0);
    // Let the insert commit, but do not poll dispatch to observe its reply.
    let mut second = begin("two").await.unwrap();
    let release = pause_writer();
    let mut dispatch = Box::pin(second.dispatched());
    assert!(futures_util::poll!(&mut dispatch).is_pending());
    release.send(()).unwrap();
    state.ledger.flush().await.unwrap();
    assert_eq!(state.ledger.pending_spend().await.unwrap().len(), 1);
    let permits = saturate();
    drop(dispatch);
    drop(second);
    drop(permits);
    state.ledger.flush().await.unwrap();
    assert!(state.ledger.pending_spend().await.unwrap().is_empty());
    assert_eq!(
        AuditLedger::open(&path, secret.clone())
            .unwrap()
            .key_spent_microdollars("tenant")
            .await
            .unwrap(),
        0
    );

    // A cancelled settlement future must still persist its actual cost, even at capacity.
    let mut sent = begin("sent").await.unwrap();
    sent.dispatched().await.unwrap();
    let release = pause_writer();
    let permits = saturate();
    let mut settlement = Box::pin(sent.settle(crate::metering::Outcome {
        endpoint: "test".into(),
        response_model: None,
        usage: Default::default(),
        cost: Some(17),
        status: 200,
        ..Default::default()
    }));
    assert!(futures_util::poll!(&mut settlement).is_pending());
    drop(settlement);
    drop(permits);
    release.send(()).unwrap();
    state.ledger.flush().await.unwrap();
    assert!(begin("over").await.is_err());
    assert_eq!(
        state.ledger.key_spent_microdollars("tenant").await.unwrap(),
        17
    );
    drop(state);
    let reopened = AuditLedger::open(&path, secret).unwrap();
    assert_eq!(reopened.key_spent_microdollars("tenant").await.unwrap(), 17);
    assert!(reopened.pending_spend().await.unwrap().is_empty());
    drop(reopened);
    let _ = std::fs::remove_file(path);
}
