"""
models/db.py
────────────
Tiny SQLite data-access layer for the NexArch chatbot.

Responsibilities
    • Create the schema on first run.
    • Manage conversations (a "conversation" == one chat thread in the
      sidebar) and the messages inside them.
    • Persist a full interaction log (user text, bot reply, detected
      intent, confidence, sentiment, latency) for analytics.

We keep this deliberately dependency-free (just the stdlib `sqlite3`)
so it runs anywhere. Each call opens a short-lived connection, which is
the safe pattern for Flask's threaded dev server.
"""

import sqlite3
import uuid
from datetime import datetime, timezone

from config import config


# ── Schema ────────────────────────────────────────────────────────────
SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT    NOT NULL,
    title       TEXT    NOT NULL DEFAULT 'New chat',
    created_at  TEXT    NOT NULL,
    updated_at  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL,
    role            TEXT    NOT NULL,          -- 'user' or 'bot'
    content         TEXT    NOT NULL,
    intent          TEXT,
    sentiment       TEXT,
    created_at      TEXT    NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations (id)
);

CREATE TABLE IF NOT EXISTS interaction_logs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id  INTEGER NOT NULL,
    user_message     TEXT    NOT NULL,
    bot_response     TEXT    NOT NULL,
    intent           TEXT,
    confidence       REAL,
    sentiment        TEXT,
    source           TEXT,                     -- 'knowledge_base'|'neural'|'fallback'
    response_time_ms INTEGER,
    created_at       TEXT    NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations (id)
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation
    ON messages (conversation_id);
CREATE INDEX IF NOT EXISTS idx_conversations_session
    ON conversations (session_id);
"""


def _now() -> str:
    """UTC ISO-8601 timestamp used for every row."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(config.DATABASE_PATH)
    conn.row_factory = sqlite3.Row          # rows behave like dicts
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    """Create tables/indexes if they do not exist yet. Idempotent."""
    with _connect() as conn:
        conn.executescript(SCHEMA)


# ── Session helpers ───────────────────────────────────────────────────
def new_session_id() -> str:
    """Generate an opaque id for a browser session."""
    return uuid.uuid4().hex


# ── Conversations ─────────────────────────────────────────────────────
def create_conversation(session_id: str, title: str = "New chat") -> int:
    ts = _now()
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO conversations (session_id, title, created_at, updated_at) "
            "VALUES (?, ?, ?, ?)",
            (session_id, title, ts, ts),
        )
        return cur.lastrowid


def get_conversations(session_id: str) -> list[dict]:
    """All conversations for a session, most recently updated first."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT c.id, c.title, c.created_at, c.updated_at, "
            "       (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count "
            "FROM conversations c "
            "WHERE c.session_id = ? "
            "ORDER BY c.updated_at DESC",
            (session_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_conversation(conversation_id: int, session_id: str) -> dict | None:
    """Fetch a single conversation, scoped to its owning session."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, title, created_at, updated_at FROM conversations "
            "WHERE id = ? AND session_id = ?",
            (conversation_id, session_id),
        ).fetchone()
        return dict(row) if row else None


def rename_conversation(conversation_id: int, session_id: str, title: str) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE conversations SET title = ?, updated_at = ? "
            "WHERE id = ? AND session_id = ?",
            (title[:80], _now(), conversation_id, session_id),
        )


def touch_conversation(conversation_id: int) -> None:
    """Bump updated_at so the thread rises to the top of the sidebar."""
    with _connect() as conn:
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (_now(), conversation_id),
        )


def delete_conversation(conversation_id: int, session_id: str) -> bool:
    """Delete a conversation and all of its messages/logs. Session-scoped."""
    with _connect() as conn:
        owned = conn.execute(
            "SELECT 1 FROM conversations WHERE id = ? AND session_id = ?",
            (conversation_id, session_id),
        ).fetchone()
        if not owned:
            return False
        conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
        conn.execute("DELETE FROM interaction_logs WHERE conversation_id = ?", (conversation_id,))
        conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        return True


# ── Messages ──────────────────────────────────────────────────────────
def add_message(
    conversation_id: int,
    role: str,
    content: str,
    intent: str | None = None,
    sentiment: str | None = None,
) -> int:
    ts = _now()
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO messages (conversation_id, role, content, intent, sentiment, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (conversation_id, role, content, intent, sentiment, ts),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (ts, conversation_id),
        )
        return cur.lastrowid


def get_messages(conversation_id: int) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT role, content, intent, sentiment, created_at FROM messages "
            "WHERE conversation_id = ? ORDER BY id ASC",
            (conversation_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_recent_turns(conversation_id: int, limit: int) -> list[dict]:
    """Last N messages (oldest→newest) — used to build model context."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages "
            "WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
            (conversation_id, limit),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]


# ── Interaction logs ──────────────────────────────────────────────────
def log_interaction(
    conversation_id: int,
    user_message: str,
    bot_response: str,
    intent: str | None,
    confidence: float | None,
    sentiment: str | None,
    source: str | None,
    response_time_ms: int | None,
) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT INTO interaction_logs "
            "(conversation_id, user_message, bot_response, intent, confidence, "
            " sentiment, source, response_time_ms, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                conversation_id,
                user_message,
                bot_response,
                intent,
                confidence,
                sentiment,
                source,
                response_time_ms,
                _now(),
            ),
        )


def get_stats() -> dict:
    """Aggregate metrics for the little analytics endpoint / README demo."""
    with _connect() as conn:
        conversations = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        messages = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        logs = conn.execute("SELECT COUNT(*) FROM interaction_logs").fetchone()[0]
        avg_latency = conn.execute(
            "SELECT AVG(response_time_ms) FROM interaction_logs"
        ).fetchone()[0]
        top_intents = conn.execute(
            "SELECT intent, COUNT(*) AS n FROM interaction_logs "
            "WHERE intent IS NOT NULL GROUP BY intent ORDER BY n DESC LIMIT 5"
        ).fetchall()
    return {
        "conversations": conversations,
        "messages": messages,
        "interactions_logged": logs,
        "avg_response_ms": round(avg_latency, 1) if avg_latency else 0,
        "top_intents": [dict(r) for r in top_intents],
    }
