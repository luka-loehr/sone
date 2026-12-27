"""One local quota shared by all audio judges, including retries."""
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

DAILY = 120
MONTHLY = 600
MAX_BODY = 12 * 1024 * 1024
MAX_OUTPUT = 4096


def validate_runs(count):
    if not 1 <= count <= 10:
        raise ValueError("Choose 1 to 10 rounds per comparison or clip")


def reserve(payload):
    if len(payload) > MAX_BODY:
        raise ValueError("Judge request exceeds 12 MiB")
    directory = Path.home() / ".local" / "state" / "sone"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(directory / "judge.sqlite3", timeout=5)
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS calls (period TEXT PRIMARY KEY, used INTEGER NOT NULL)")
            today = datetime.now(timezone.utc).date().isoformat()
            for period, limit in ((today, DAILY), (today[:7], MONTHLY)):
                result = db.execute(
                    "INSERT INTO calls VALUES (?,1) ON CONFLICT(period) DO UPDATE "
                    "SET used=used+1 WHERE used < ?", (period, limit))
                if result.rowcount != 1:
                    raise RuntimeError(f"Audio judge quota reached for {period}")
    finally:
        db.close()
