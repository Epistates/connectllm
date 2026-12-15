//! Run with a SQLite path. Replace the client builder with your configured endpoints.
use connectllm::core::{AttemptQuote, AttemptReceipt, Measurement};
use connectllm::engine::accounting::{AttemptEvent, AttemptSink};
use connectllm::prelude::Client;
use rusqlite::{Connection, params};
use std::time::Duration;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn open(path: &str) -> Result<Connection> {
    let db = Connection::open(path)?;
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS attempts(
        id TEXT PRIMARY KEY, revision INTEGER NOT NULL, amount INTEGER NOT NULL,
        unresolved INTEGER NOT NULL, snapshot TEXT NOT NULL)",
    )?;
    Ok(db)
}

// One atomic statement checks the shared ceiling and commits revision zero.
fn reserve(db: &Connection, quote: &AttemptQuote, ceiling: i64) -> Result<bool> {
    let Some(amount) = quote.upper_microdollars.and_then(|v| i64::try_from(v).ok()) else {
        return Ok(false);
    };
    Ok(db.execute(
        "INSERT INTO attempts
        SELECT ?1,0,?2,1,?3 WHERE ?2 <= ?4 - (SELECT coalesce(sum(amount),0) FROM attempts)",
        params![
            quote.attempt_id,
            amount,
            serde_json::to_string(quote)?,
            ceiling
        ],
    )? == 1)
}

fn apply(db: &Connection, r: &AttemptReceipt) -> Result<()> {
    let unresolved = !matches!(
        r.measurement,
        Measurement::Confirmed | Measurement::NeverDispatched | Measurement::NotBilled
    );
    db.execute(
        "INSERT INTO attempts VALUES (?1,?2,?3,?4,?5)
        ON CONFLICT(id) DO UPDATE SET revision=excluded.revision, amount=excluded.amount,
        unresolved=excluded.unresolved, snapshot=excluded.snapshot
        WHERE excluded.revision > attempts.revision",
        params![
            r.quote.attempt_id,
            i64::try_from(r.revision)?,
            i64::try_from(r.retained_microdollars.ok_or("unknown amount")?)?,
            unresolved,
            serde_json::to_string(r)?
        ],
    )?;
    Ok(())
}

fn main() -> Result<()> {
    let path = std::env::args().nth(1).ok_or("supply a SQLite path")?;
    let db = open(&path)?;
    let pending: i64 = db.query_row(
        "SELECT count(*) FROM attempts WHERE unresolved",
        [],
        |row| row.get(0),
    )?;
    println!("{pending} unresolved attempts");
    let (sink, mut events) = AttemptSink::channel(64, Duration::from_secs(2));
    let worker = std::thread::spawn(move || -> Result<()> {
        while let Some(event) = events.blocking_recv() {
            match event {
                AttemptEvent::Admit { quote, reply } => {
                    let admitted = reserve(&db, &quote, 1_000_000)?;
                    let _ = reply.send(admitted);
                }
                AttemptEvent::Receipt(receipt) => apply(&db, &receipt)?,
            }
        }
        Ok(())
    });
    let client = Client::builder().with_attempt_sink(sink).build();
    // Run chat calls with distinct CallContext::with_request_id values here.
    drop(client);
    worker.join().expect("ledger worker panicked")
}

#[test]
fn restart_duplicate_and_correction() -> Result<()> {
    use connectllm::core::{AttemptOutcome, PriceSource, Usage};
    let path = std::env::temp_dir().join(format!(
        "attempt-ledger-{}-{}.sqlite",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    let path = path.to_str().unwrap();
    let quote = AttemptQuote {
        request_id: "session".into(),
        attempt_id: "a".into(),
        endpoint: "ep".into(),
        model: "m".into(),
        price_source: PriceSource::Catalog,
        pricing: Some(Default::default()),
        upper_microdollars: Some(80),
        remaining_microdollars: None,
    };
    let db = open(path)?;
    assert!(reserve(&db, &quote, 100)?);
    drop(db);
    let db = open(path)?;
    let mut other = quote.clone();
    other.attempt_id = "b".into();
    assert!(!reserve(&db, &other, 100)?);
    let r = AttemptReceipt {
        quote,
        revision: 1,
        outcome: AttemptOutcome::Success,
        measurement: Measurement::Estimated,
        provider_request_id: None,
        usage: Usage::default(),
        provider_microdollars: None,
        estimated_microdollars: Some(15),
        retained_microdollars: Some(15),
    };
    apply(&db, &r)?;
    apply(&db, &r)?;
    assert!(reserve(&db, &other, 100)?);
    let confirmed = r.confirmed(10).unwrap();
    apply(&db, &confirmed)?;
    apply(&db, &confirmed)?;
    apply(&db, &r)?;
    let totals: (i64, i64) = db.query_row(
        "SELECT sum(amount),sum(unresolved) FROM attempts",
        [],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    assert_eq!(totals, (90, 1));
    drop(db);
    std::fs::remove_file(path)?;
    Ok(())
}
