"""SQLite storage for accounts, API keys and optimisation runs."""

import hashlib
import secrets
import sqlite3
from datetime import UTC, datetime

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    id INTEGER PRIMARY KEY, email TEXT NOT NULL, plan TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 0, stripe_subscription TEXT);
CREATE TABLE IF NOT EXISTS api_keys (
    key_hash TEXT PRIMARY KEY, account_id INTEGER NOT NULL REFERENCES accounts(id));
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, account_id INTEGER NOT NULL REFERENCES accounts(id),
    status TEXT NOT NULL, stage TEXT, calls INTEGER NOT NULL DEFAULT 0,
    request TEXT NOT NULL, result TEXT, error TEXT, created_at TEXT NOT NULL,
    deleted INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS audit (
    at TEXT NOT NULL, account_id INTEGER NOT NULL, action TEXT NOT NULL, target TEXT);
"""


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat()


class Database:
    """All methods are synchronous and tiny, so they are atomic within one worker."""

    def __init__(self, path: str):
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        columns = {row["name"] for row in self.conn.execute("PRAGMA table_info(runs)")}
        if "deleted" not in columns:  # database created by an earlier version
            self.conn.execute("ALTER TABLE runs ADD COLUMN deleted INTEGER NOT NULL DEFAULT 0")

    def create_account(self, email: str, plan: str, active: bool) -> tuple[int, str]:
        cur = self.conn.execute("INSERT INTO accounts (email, plan, active) VALUES (?, ?, ?)",
                                (email, plan, int(active)))
        return cur.lastrowid, self.add_key(cur.lastrowid)

    def add_key(self, account_id: int) -> str:
        key = "pf_" + secrets.token_urlsafe(32)
        self.conn.execute("INSERT INTO api_keys VALUES (?, ?)", (_hash(key), account_id))
        return key  # only the hash is stored

    def key_count(self, account_id: int) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM api_keys WHERE account_id = ?",
                                 (account_id,)).fetchone()[0]

    def account_by_key(self, key: str):
        return self.conn.execute(
            "SELECT a.* FROM accounts a JOIN api_keys k ON k.account_id = a.id "
            "WHERE k.key_hash = ? AND a.active = 1", (_hash(key),)).fetchone()

    def activate(self, account_id: int, subscription: str | None) -> None:
        self.conn.execute("UPDATE accounts SET active = 1, stripe_subscription = ? "
                          "WHERE id = ?", (subscription, account_id))

    def deactivate_subscription(self, subscription: str) -> None:
        self.conn.execute("UPDATE accounts SET active = 0 WHERE stripe_subscription = ?",
                          (subscription,))

    def runs_this_month(self, account_id: int) -> int:
        # Failed runs do not count against the quota.
        return self.conn.execute(
            "SELECT COUNT(*) FROM runs WHERE account_id = ? AND status != 'failed' "
            "AND substr(created_at, 1, 7) = ?", (account_id, _now()[:7])).fetchone()[0]

    def create_run(self, account_id: int, request: str) -> str:
        run_id = secrets.token_hex(12)
        self.conn.execute(
            "INSERT INTO runs (id, account_id, status, stage, request, created_at) "
            "VALUES (?, ?, 'running', 'queued', ?, ?)", (run_id, account_id, request, _now()))
        return run_id

    def update_run(self, run_id: str, **fields) -> None:
        allowed = {"status", "stage", "calls", "result", "error"}
        if not fields or set(fields) - allowed:
            raise ValueError("unknown run field")
        sets = ", ".join(f"{name} = ?" for name in fields)
        self.conn.execute(f"UPDATE runs SET {sets} WHERE id = ?", (*fields.values(), run_id))

    def get_run(self, run_id: str, account_id: int):
        return self.conn.execute("SELECT * FROM runs WHERE id = ? AND account_id = ? "
                                 "AND deleted = 0",
                                 (run_id, account_id)).fetchone()

    def list_runs(self, account_id: int, limit: int = 50):
        return self.conn.execute(
            "SELECT id, status, calls, request, created_at FROM runs "
            "WHERE account_id = ? AND deleted = 0 ORDER BY created_at DESC LIMIT ?",
            (account_id, limit)).fetchall()

    def erase_run(self, run_id: str) -> None:
        # Customer data is wiped; the empty row stays so deleting cannot reset the quota.
        self.conn.execute("UPDATE runs SET deleted = 1, request = '', result = NULL, "
                          "error = NULL WHERE id = ?", (run_id,))

    def rotate_key(self, old_key: str, account_id: int) -> str:
        self.conn.execute("DELETE FROM api_keys WHERE key_hash = ?", (_hash(old_key),))
        return self.add_key(account_id)

    def audit(self, account_id: int, action: str, target: str = "") -> None:
        self.conn.execute("INSERT INTO audit VALUES (?, ?, ?, ?)",
                          (_now(), account_id, action, target))

    def audit_log(self, account_id: int, limit: int = 100):
        return self.conn.execute(
            "SELECT at, action, target FROM audit WHERE account_id = ? "
            "ORDER BY rowid DESC LIMIT ?", (account_id, limit)).fetchall()

    def fail_interrupted(self) -> None:
        self.conn.execute("UPDATE runs SET status = 'failed', error = 'server restarted' "
                          "WHERE status = 'running'")
