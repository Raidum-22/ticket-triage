"""SQLite storage for triaged tickets."""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager

from triage import CATEGORIES, PRIORITIES, PRIORITY_LABEL

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ref        TEXT,
    subject    TEXT,
    body       TEXT NOT NULL,
    category   TEXT NOT NULL,
    priority   TEXT NOT NULL,
    sentiment  TEXT NOT NULL,
    team       TEXT NOT NULL,
    reply      TEXT NOT NULL,
    engine     TEXT NOT NULL,
    attempts   INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_tickets_category ON tickets(category);
CREATE INDEX IF NOT EXISTS idx_tickets_priority ON tickets(priority);
"""

FILTER_COLUMNS = ("category", "priority", "team", "sentiment")


def db_path() -> str:
    return os.environ.get("TRIAGE_DB", os.path.join(BASE_DIR, "data", "triage.db"))


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(db_path())
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def session():
    """Open a connection, commit on success, always close."""
    conn = connect()
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db() -> None:
    os.makedirs(os.path.dirname(db_path()) or ".", exist_ok=True)
    with session() as conn:
        conn.executescript(SCHEMA)


def row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["display_id"] = d["ref"] or f"T-{d['id']:04d}"
    d["priority_label"] = PRIORITY_LABEL.get(d["priority"], "")
    return d


def insert_ticket(conn, *, ref, subject, body, result, engine, attempts) -> int:
    cur = conn.execute(
        """INSERT INTO tickets (ref, subject, body, category, priority, sentiment, team, reply, engine, attempts)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (ref, subject, body, result.category, result.priority, result.sentiment,
         result.team, result.reply, engine, attempts),
    )
    return cur.lastrowid


def _where(filters: dict) -> tuple[str, list]:
    clauses, params = [], []
    for col in FILTER_COLUMNS:
        value = (filters.get(col) or "").strip()
        if value:
            clauses.append(f"{col} = ?")
            params.append(value)
    q = (filters.get("q") or "").strip()
    if q:
        clauses.append("(subject LIKE ? OR body LIKE ? OR ref LIKE ?)")
        params += [f"%{q}%"] * 3
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params


def list_tickets(filters: dict | None = None, limit: int = 1000) -> list[dict]:
    where, params = _where(filters or {})
    with session() as conn:
        rows = conn.execute(
            f"SELECT * FROM tickets{where} ORDER BY id DESC LIMIT ?", [*params, limit]
        ).fetchall()
    return [row_to_dict(r) for r in rows]


def get_ticket(ticket_id: int) -> dict | None:
    with session() as conn:
        row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
    return row_to_dict(row) if row else None


def update_reply(ticket_id: int, reply: str) -> bool:
    with session() as conn:
        cur = conn.execute("UPDATE tickets SET reply = ? WHERE id = ?", (reply, ticket_id))
    return cur.rowcount > 0


def clear_all() -> int:
    with session() as conn:
        cur = conn.execute("DELETE FROM tickets")
    return cur.rowcount


def stats(filters: dict | None = None) -> dict:
    """Volume by category, split by priority, plus sentiment/team totals."""
    where, params = _where(filters or {})
    with session() as conn:
        pair_rows = conn.execute(
            f"SELECT category, priority, COUNT(*) n FROM tickets{where} GROUP BY category, priority", params
        ).fetchall()
        sentiment_rows = conn.execute(
            f"SELECT sentiment, COUNT(*) n FROM tickets{where} GROUP BY sentiment", params
        ).fetchall()
        team_rows = conn.execute(
            f"SELECT team, COUNT(*) n FROM tickets{where} GROUP BY team", params
        ).fetchall()
    matrix = {p: [0] * len(CATEGORIES) for p in PRIORITIES}
    for r in pair_rows:
        if r["category"] in CATEGORIES and r["priority"] in matrix:
            matrix[r["priority"]][CATEGORIES.index(r["category"])] = r["n"]
    by_category = [sum(matrix[p][i] for p in PRIORITIES) for i in range(len(CATEGORIES))]
    return {
        "total": sum(by_category),
        "categories": list(CATEGORIES),
        "priorities": list(PRIORITIES),
        "priority_labels": PRIORITY_LABEL,
        "matrix": matrix,
        "by_category": by_category,
        "by_sentiment": {r["sentiment"]: r["n"] for r in sentiment_rows},
        "by_team": {r["team"]: r["n"] for r in team_rows},
    }
