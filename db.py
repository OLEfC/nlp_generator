import sqlite3
import json


def init_db(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS texts (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            topic      TEXT,
            theme      TEXT,
            text_type  TEXT DEFAULT 'article',
            status     TEXT DEFAULT 'pending',
            plan       TEXT,
            word_count INTEGER DEFAULT 0,
            filepath   TEXT
        )
    """)
    # migrate older DBs that lack text_type column
    cols = [r[1] for r in conn.execute("PRAGMA table_info(texts)").fetchall()]
    if "text_type" not in cols:
        conn.execute("ALTER TABLE texts ADD COLUMN text_type TEXT DEFAULT 'article'")
    conn.commit()
    return conn


def insert_texts(conn: sqlite3.Connection, topic: str, themes: list[str], text_types: list[str]) -> None:
    conn.executemany(
        "INSERT INTO texts (topic, theme, text_type) VALUES (?, ?, ?)",
        [(topic, t, tt) for t, tt in zip(themes, text_types)],
    )
    conn.commit()


def get_pending(conn: sqlite3.Connection) -> list[tuple]:
    return conn.execute(
        "SELECT id, topic, theme, text_type FROM texts WHERE status = 'pending'"
    ).fetchall()


def stats(conn: sqlite3.Connection) -> dict:
    rows = conn.execute(
        "SELECT status, COUNT(*) FROM texts GROUP BY status"
    ).fetchall()
    return dict(rows)


def update_status(conn: sqlite3.Connection, text_id: int, status: str) -> None:
    conn.execute("UPDATE texts SET status = ? WHERE id = ?", (status, text_id))
    conn.commit()


def save_plan(conn: sqlite3.Connection, text_id: int, plan: list[dict]) -> None:
    conn.execute(
        "UPDATE texts SET plan = ?, status = 'generating' WHERE id = ?",
        (json.dumps(plan), text_id),
    )
    conn.commit()


def save_done(conn: sqlite3.Connection, text_id: int, word_count: int, filepath: str) -> None:
    conn.execute(
        "UPDATE texts SET word_count = ?, filepath = ?, status = 'done' WHERE id = ?",
        (word_count, filepath, text_id),
    )
    conn.commit()
