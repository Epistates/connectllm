"""Compare a verified, offline gateway ledger snapshot to daily invoice totals."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sqlite3
import subprocess
import sys


def compare(db, invoice, start, end):
    from datetime import date
    start = date.fromisoformat(start).isoformat()
    end = date.fromisoformat(end).isoformat()
    if start > end:
        raise ValueError("invalid date interval")
    billed, recorded, estimates = defaultdict(int), {}, {}
    for row in csv.DictReader(invoice):
        day = date.fromisoformat(row["utc_day"]).isoformat()
        if start <= day <= end:
            billed[day, row["endpoint"], row["model"]] += int(row["microdollars"])
    for day, ep, model, cost, estimated in db.execute("""
        SELECT date(timestamp_ms/1000,'unixepoch') AS day, endpoint, model,
               SUM(cost_microdollars),
               SUM(CASE WHEN usage_source IN ('estimated','partial','estimate') THEN cost_microdollars ELSE 0 END)
        FROM audit_events WHERE day BETWEEN ? AND ? GROUP BY day,endpoint,model
    """, (start, end)):
        recorded[day, ep, model] = cost
        estimates[day, ep, model] = estimated
    for key in sorted(set(billed) | set(recorded)):
        expected, actual = billed.get(key, 0), recorded.get(key, 0)
        status = ("invoice_only" if key not in recorded else "ledger_only" if key not in billed
                  else "difference" if expected != actual else "match")
        yield (*key, expected, actual, estimates.get(key, 0), expected - actual, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("invoice", type=argparse.FileType("r"))
    parser.add_argument("start", help="First inclusive UTC day, YYYY-MM-DD")
    parser.add_argument("end", help="Last inclusive UTC day, YYYY-MM-DD")
    parser.add_argument("--binary", default="connectllm")
    args = parser.parse_args()
    subprocess.run([args.binary, "ledger", "verify", "--db", args.snapshot], check=True, stdout=sys.stderr)
    db = sqlite3.connect(args.snapshot.resolve().as_uri() + "?mode=ro", uri=True)
    writer = csv.writer(sys.stdout)
    writer.writerow(["utc_day", "endpoint", "model", "invoice", "ledger", "estimated", "difference", "status"])
    mismatch = False
    for row in compare(db, args.invoice, args.start, args.end):
        writer.writerow(row)
        mismatch |= row[-1] != "match"
    count, amount = db.execute("SELECT COUNT(*),COALESCE(SUM(amount),0) FROM pending_spend").fetchone()
    print(f"Unresolved holds across all dates {count}, {amount} microdollars", file=sys.stderr)
    db.close()
    return int(mismatch or count > 0)


if __name__ == "__main__":
    sys.exit(main())
