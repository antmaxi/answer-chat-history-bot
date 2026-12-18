"""SQLite storage: schema, connection helper, and the FTS triggers."""

import json
import logging
import re
import sqlite3
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from . import config, i18n

log = logging.getLogger("answerbot")

_CORRUPT_HINTS = ("malformed", "not a database")

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
  id         INTEGER PRIMARY KEY,
  chat_id    INTEGER NOT NULL,
  msg_id     INTEGER NOT NULL,
  reply_to   INTEGER,
  sender_id  INTEGER,
  sender     TEXT,
  ts         INTEGER NOT NULL,
  text       TEXT NOT NULL,
  UNIQUE (chat_id, msg_id)
);

CREATE INDEX IF NOT EXISTS idx_messages_chat_ts ON messages (chat_id, ts);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
  text, content='messages', content_rowid='id', tokenize='unicode61'
);

-- Document frequency per term (messages containing it). Used by /stats a b.
-- Terms are stems: triggers index stem_text(), not the raw message body.
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts_vocab USING fts5vocab(messages_fts, row);

-- Keep the FTS index in sync with the messages table. stem_text() is a
-- connection function registered in connect(); FTS5 'rebuild' would re-read
-- raw messages.text and undo the stems, so do not use it.
CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
  INSERT INTO messages_fts (rowid, text) VALUES (new.id, stem_text(new.text));
END;
CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
  INSERT INTO messages_fts (messages_fts, rowid, text) VALUES ('delete', old.id, stem_text(old.text));
END;
CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE ON messages BEGIN
  INSERT INTO messages_fts (messages_fts, rowid, text) VALUES ('delete', old.id, stem_text(old.text));
  INSERT INTO messages_fts (rowid, text) VALUES (new.id, stem_text(new.text));
END;

CREATE TABLE IF NOT EXISTS windows (
  id        INTEGER PRIMARY KEY,
  chat_id   INTEGER NOT NULL,
  first_msg INTEGER NOT NULL,
  last_msg  INTEGER NOT NULL,
  ts_start  INTEGER NOT NULL,
  ts_end    INTEGER NOT NULL,
  speakers  TEXT,
  text      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_windows_range ON windows (chat_id, first_msg, last_msg);

CREATE TABLE IF NOT EXISTS window_vecs (
  window_id INTEGER PRIMARY KEY REFERENCES windows(id) ON DELETE CASCADE,
  vec       BLOB NOT NULL
);

-- Per-message embeddings. Vector search ranks these, then query-time expansion
-- grows a thread around each hit. Window vectors are leftover from older
-- indexes and are no longer written.
CREATE TABLE IF NOT EXISTS message_vecs (
  message_id INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
  vec        BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS state (
  chat_id             INTEGER PRIMARY KEY,
  last_indexed_msg_id INTEGER NOT NULL DEFAULT 0
);

-- Real display names keyed by the stable telegram user id, so the exporter's
-- private contact labels (stored in messages.sender) can be overridden. Filled
-- from live messages, an API backfill, or a manual mapping — see people.py.
CREATE TABLE IF NOT EXISTS people (
  sender_id    INTEGER PRIMARY KEY,
  display_name TEXT NOT NULL,
  username     TEXT,
  source       TEXT NOT NULL DEFAULT 'live',
  updated_at   INTEGER NOT NULL
);

-- getChatMember misses for /resolve, so a later pass skips people who left
-- (or that the API refused) instead of burning the rate limit on them again.
CREATE TABLE IF NOT EXISTS resolve_misses (
  sender_id  INTEGER PRIMARY KEY,
  reason     TEXT NOT NULL,
  updated_at INTEGER NOT NULL
);

-- Stable anonymous ordinals for SPEAKER_LABEL=id, and the fallback under
-- SPEAKER_LABEL=name: a sequential "User N" assigned once so it doesn't
-- expose the real telegram id or the exporter's contact labels.
CREATE TABLE IF NOT EXISTS aliases (
  sender_id INTEGER PRIMARY KEY,
  ordinal   INTEGER NOT NULL UNIQUE
);

-- DM: last chat the user chose with /chat (unused; the bot is pinned to one chat).
CREATE TABLE IF NOT EXISTS dm_prefs (
  user_id INTEGER PRIMARY KEY,
  chat_id INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS query_log (
  id          INTEGER PRIMARY KEY,
  ts          INTEGER NOT NULL,
  question    TEXT NOT NULL,
  chat_ids    TEXT,
  window_ids  TEXT NOT NULL,
  cited_ids   TEXT NOT NULL,
  latency_ms  INTEGER,
  search_ms   INTEGER,
  llm_ms      INTEGER,
  model       TEXT,
  user_id     INTEGER,
  answer      TEXT,
  abstain     INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS answer_reviews (
  id           INTEGER PRIMARY KEY,
  query_id     INTEGER NOT NULL,
  user_id      INTEGER NOT NULL,
  rating       INTEGER NOT NULL CHECK (rating >= 0 AND rating <= 5),
  comment      TEXT,
  include_qa   INTEGER NOT NULL DEFAULT 1,
  ts           INTEGER NOT NULL,
  UNIQUE (query_id, user_id),
  FOREIGN KEY (query_id) REFERENCES query_log(id)
);

CREATE INDEX IF NOT EXISTS idx_answer_reviews_ts ON answer_reviews (ts DESC);

-- One row per administrator per saved review version. `sent=0` is the
-- delivery obligation; a restart retries those rows instead of relying on
-- the asker to submit again.
CREATE TABLE IF NOT EXISTS review_notifications (
  id          INTEGER PRIMARY KEY,
  review_id   INTEGER NOT NULL,
  admin_id    INTEGER NOT NULL,
  review_ts   INTEGER NOT NULL,
  fingerprint TEXT NOT NULL,
  sent        INTEGER NOT NULL DEFAULT 0,
  UNIQUE (review_id, admin_id, review_ts)
);

-- Per-user UI language (ru/en). Missing row means the default (Russian).
CREATE TABLE IF NOT EXISTS user_prefs (
  user_id INTEGER PRIMARY KEY,
  lang    TEXT NOT NULL
);

-- Community FAQ wiki (ru-ch/faq). Separate from messages so citations are
-- GitHub Pages URLs, not t.me links, and thread expansion does not apply.
CREATE TABLE IF NOT EXISTS faq_pages (
  path       TEXT PRIMARY KEY,
  title      TEXT NOT NULL,
  url        TEXT NOT NULL,
  sha        TEXT NOT NULL,
  updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS faq_chunks (
  id      INTEGER PRIMARY KEY,
  path    TEXT NOT NULL REFERENCES faq_pages(path) ON DELETE CASCADE,
  heading TEXT NOT NULL,
  text    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_faq_chunks_path ON faq_chunks (path);

CREATE VIRTUAL TABLE IF NOT EXISTS faq_fts USING fts5(
  text, content='faq_chunks', content_rowid='id', tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS faq_chunks_ai AFTER INSERT ON faq_chunks BEGIN
  INSERT INTO faq_fts (rowid, text) VALUES (new.id, stem_text(new.text));
END;
CREATE TRIGGER IF NOT EXISTS faq_chunks_ad AFTER DELETE ON faq_chunks BEGIN
  INSERT INTO faq_fts (faq_fts, rowid, text) VALUES ('delete', old.id, stem_text(old.text));
END;
CREATE TRIGGER IF NOT EXISTS faq_chunks_au AFTER UPDATE ON faq_chunks BEGIN
  INSERT INTO faq_fts (faq_fts, rowid, text) VALUES ('delete', old.id, stem_text(old.text));
  INSERT INTO faq_fts (rowid, text) VALUES (new.id, stem_text(new.text));
END;

-- Migration markers (fts_stem, embed_passage). Not part of the chat corpus.
CREATE TABLE IF NOT EXISTS meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS faq_vecs (
  chunk_id INTEGER PRIMARY KEY REFERENCES faq_chunks(id) ON DELETE CASCADE,
  vec      BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS faq_state (
  repo       TEXT PRIMARY KEY,
  sha        TEXT NOT NULL,
  updated_at INTEGER NOT NULL
);

-- One embedding per person who posted #ichbin. Separate from message_vecs
-- and from question answering. See ichbin.py.
CREATE TABLE IF NOT EXISTS ichbin_profiles (
  sender_id   INTEGER PRIMARY KEY,
  text        TEXT NOT NULL,
  msg_count   INTEGER NOT NULL,
  chat_id     INTEGER NOT NULL,
  msg_id      INTEGER NOT NULL,
  updated_at  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS ichbin_vecs (
  sender_id INTEGER PRIMARY KEY REFERENCES ichbin_profiles(sender_id) ON DELETE CASCADE,
  vec       BLOB NOT NULL
);
"""


def connect(path: Path | str | None = None, check_same_thread: bool = True) -> sqlite3.Connection:
    """Open the database, creating the schema if it isn't there yet.

    The bot runs DB work in a thread pool (via asyncio.to_thread), so it opens
    with check_same_thread=False and serializes access with its own lock — see
    bot.py. Single-threaded callers (the CLIs) keep the default guard.

    WAL leftovers from a killed writer can make the next open fail with
    "database disk image is malformed". One retry drops -wal/-shm/-journal
    (uncheckpointed writes are lost) and reopens; if WAL still cannot start,
    DELETE journal mode is used instead.
    """
    db_path = _resolve_path(path)
    is_memory = db_path == ":memory:"
    if not is_memory:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    conn = None
    try:
        conn = _open(db_path, check_same_thread)
        _configure(conn, wal=True)
    except sqlite3.DatabaseError as e:
        if conn is not None:
            conn.close()
            conn = None
        if is_memory or not _looks_corrupt(e):
            raise
        n = _discard_sidecars(Path(db_path))
        log.warning(
            "sqlite %s: %s; dropped %s WAL/journal sidecar(s) and retrying",
            db_path, e, n,
        )
        try:
            conn = _open(db_path, check_same_thread)
            _configure(conn, wal=True)
        except sqlite3.DatabaseError as e2:
            if conn is None:
                raise _corrupt_error(db_path, e2) from e2
            try:
                _configure(conn, wal=False)
            except sqlite3.DatabaseError as e3:
                conn.close()
                raise _corrupt_error(db_path, e3) from e3
            log.warning(
                "sqlite %s could not enable WAL (%s); using DELETE journal",
                db_path, e2,
            )

    assert conn is not None
    conn.executescript(SCHEMA)
    migrate(conn)
    return conn


def checkpoint(conn: sqlite3.Connection) -> None:
    """Flush the WAL into the main file so a restart does not have to replay it."""
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except sqlite3.Error:
        pass


def _resolve_path(path: Path | str | None) -> Path | str:
    if path is None:
        return Path(config.DB_PATH)
    if str(path) == ":memory:":
        return ":memory:"
    return Path(path)


def _looks_corrupt(err: BaseException) -> bool:
    msg = str(err).lower()
    return any(h in msg for h in _CORRUPT_HINTS)


def _corrupt_error(db_path: Path | str, err: BaseException) -> sqlite3.DatabaseError:
    return sqlite3.DatabaseError(
        f"{db_path} is corrupted ({err}). Stop every process using this file "
        f"(docker compose stop), then restore a copy or re-run ingest and index."
    )


def _sidecar_paths(db_path: Path) -> tuple[Path, Path, Path]:
    name = db_path.name
    parent = db_path.parent
    return (
        parent / f"{name}-wal",
        parent / f"{name}-shm",
        parent / f"{name}-journal",
    )


def _discard_sidecars(db_path: Path) -> int:
    """Remove WAL/SHM/journal leftovers. Returns how many files were deleted."""
    n = 0
    for side in _sidecar_paths(db_path):
        if side.exists():
            side.unlink()
            n += 1
    return n


def _open(db_path: Path | str, check_same_thread: bool) -> sqlite3.Connection:
    try:
        conn = sqlite3.connect(
            db_path, check_same_thread=check_same_thread, timeout=30
        )
    except sqlite3.OperationalError as e:
        if _looks_corrupt(e):
            raise
        raise sqlite3.OperationalError(
            f"cannot open {db_path} ({e}); is the directory writable?"
        ) from e
    conn.row_factory = sqlite3.Row
    return conn


def _configure(conn: sqlite3.Connection, *, wal: bool) -> None:
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute(f"PRAGMA journal_mode={'WAL' if wal else 'DELETE'}")
    conn.execute("PRAGMA foreign_keys=ON")
    from .stem import stem_text

    conn.create_function("stem_text", 1, stem_text, deterministic=True)


_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def ensure_column(conn: sqlite3.Connection, table: str, column: str, decl: str) -> bool:
    """ADD COLUMN if it is missing. Returns True if the column was added.

    Table/column names must be simple identifiers — this is a migration helper,
    not a general SQL builder.
    """
    if not _IDENT.match(table) or not _IDENT.match(column):
        raise ValueError("table and column must be simple identifiers")
    cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    if column in cols:
        return False
    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
    conn.commit()
    return True


# Bump when the stemmer or what it indexes changes. Old files rebuild FTS once.
FTS_STEM_VERSION = "snowball-v1"


def meta_get(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return None if row is None else row[0]


def meta_set(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        """INSERT INTO meta (key, value) VALUES (?, ?)
           ON CONFLICT(key) DO UPDATE SET value=excluded.value""",
        (key, value),
    )
    conn.commit()


def _rebuild_stemmed_fts(conn: sqlite3.Connection) -> None:
    """Drop keyword indexes and refill them with stem_text() output.

    CREATE TRIGGER IF NOT EXISTS will not replace triggers already stored in
    an older file, and those indexed the raw body. FTS5 'rebuild' re-reads
    the content table and would undo the stems, so this walks the rows.
    """
    n_msg = conn.execute("SELECT count(*) FROM messages").fetchone()[0]
    n_faq = conn.execute("SELECT count(*) FROM faq_chunks").fetchone()[0]
    if n_msg or n_faq:
        log.info("rebuilding stemmed FTS (%s messages, %s faq chunks)", n_msg, n_faq)
    conn.executescript(
        """
        DROP TRIGGER IF EXISTS messages_ai;
        DROP TRIGGER IF EXISTS messages_ad;
        DROP TRIGGER IF EXISTS messages_au;
        DROP TABLE IF EXISTS messages_fts_vocab;
        DROP TABLE IF EXISTS messages_fts;

        CREATE VIRTUAL TABLE messages_fts USING fts5(
          text, content='messages', content_rowid='id', tokenize='unicode61'
        );
        CREATE VIRTUAL TABLE messages_fts_vocab USING fts5vocab(messages_fts, row);

        CREATE TRIGGER messages_ai AFTER INSERT ON messages BEGIN
          INSERT INTO messages_fts (rowid, text) VALUES (new.id, stem_text(new.text));
        END;
        CREATE TRIGGER messages_ad AFTER DELETE ON messages BEGIN
          INSERT INTO messages_fts (messages_fts, rowid, text)
            VALUES ('delete', old.id, stem_text(old.text));
        END;
        CREATE TRIGGER messages_au AFTER UPDATE ON messages BEGIN
          INSERT INTO messages_fts (messages_fts, rowid, text)
            VALUES ('delete', old.id, stem_text(old.text));
          INSERT INTO messages_fts (rowid, text) VALUES (new.id, stem_text(new.text));
        END;

        DROP TRIGGER IF EXISTS faq_chunks_ai;
        DROP TRIGGER IF EXISTS faq_chunks_ad;
        DROP TRIGGER IF EXISTS faq_chunks_au;
        DROP TABLE IF EXISTS faq_fts;

        CREATE VIRTUAL TABLE faq_fts USING fts5(
          text, content='faq_chunks', content_rowid='id', tokenize='unicode61'
        );
        CREATE TRIGGER faq_chunks_ai AFTER INSERT ON faq_chunks BEGIN
          INSERT INTO faq_fts (rowid, text) VALUES (new.id, stem_text(new.text));
        END;
        CREATE TRIGGER faq_chunks_ad AFTER DELETE ON faq_chunks BEGIN
          INSERT INTO faq_fts (faq_fts, rowid, text)
            VALUES ('delete', old.id, stem_text(old.text));
        END;
        CREATE TRIGGER faq_chunks_au AFTER UPDATE ON faq_chunks BEGIN
          INSERT INTO faq_fts (faq_fts, rowid, text)
            VALUES ('delete', old.id, stem_text(old.text));
          INSERT INTO faq_fts (rowid, text) VALUES (new.id, stem_text(new.text));
        END;
        """
    )
    conn.execute(
        "INSERT INTO messages_fts(rowid, text) SELECT id, stem_text(text) FROM messages"
    )
    conn.execute(
        "INSERT INTO faq_fts(rowid, text) SELECT id, stem_text(text) FROM faq_chunks"
    )
    conn.commit()


def migrate(conn: sqlite3.Connection) -> None:
    """Apply additive schema changes that CREATE IF NOT EXISTS cannot cover.

    New tables go in SCHEMA. New columns on existing tables go here via
    ensure_column, so a DB created on an older commit still opens.
    """
    ensure_column(conn, "query_log", "user_id", "INTEGER")
    ensure_column(conn, "query_log", "search_ms", "INTEGER")
    ensure_column(conn, "query_log", "llm_ms", "INTEGER")
    ensure_column(conn, "query_log", "wrong_source", "INTEGER NOT NULL DEFAULT 0")
    ensure_column(conn, "query_log", "answer", "TEXT")
    ensure_column(conn, "query_log", "abstain", "INTEGER NOT NULL DEFAULT 0")
    if meta_get(conn, "fts_stem") != FTS_STEM_VERSION:
        _rebuild_stemmed_fts(conn)
        meta_set(conn, "fts_stem", FTS_STEM_VERSION)


def _iso_utc(ts: int | None) -> str | None:
    """Format a unix timestamp in the same display timezone as /info."""
    if ts is None:
        return None
    tz = config.display_timezone()
    local = datetime.fromtimestamp(int(ts), timezone.utc).astimezone(tz)
    off = local.strftime("%z")
    return local.strftime("%Y-%m-%d %H:%M:%S") + f" UTC{off[:3]}:{off[3:5]}"


def _admin_predicate(admin_ids: set[int] | frozenset[int]) -> tuple[str, tuple[int, ...]]:
    """SQL fragment matching query_log rows asked by current admins.

    Empty admin set → never matches (all questions count as others).
    """
    ids = tuple(sorted(int(x) for x in admin_ids))
    if not ids:
        return "0", ()
    placeholders = ",".join("?" * len(ids))
    return f"user_id IN ({placeholders})", ids


def _non_admin_predicate(admin_ids: set[int] | frozenset[int]) -> tuple[str, tuple[int, ...]]:
    """SQL fragment matching query_log rows not asked by current admins.

    NULL user_id (CLI / logs from before that column) counts as others.
    Empty admin set → matches every row.
    """
    ids = tuple(sorted(int(x) for x in admin_ids))
    if not ids:
        return "1", ()
    placeholders = ",".join("?" * len(ids))
    return f"(user_id IS NULL OR user_id NOT IN ({placeholders}))", ids


def _last_non_admin_ask_ts(conn: sqlite3.Connection) -> int | None:
    pred, params = _non_admin_predicate(config.ADMIN_USER_IDS)
    row = conn.execute(f"SELECT MAX(ts) FROM query_log WHERE {pred}", params).fetchone()
    ts = row[0] if row else None
    return int(ts) if ts is not None else None


def _question_windows(conn: sqlite3.Connection, now_ts: int) -> dict[str, int]:
    """Rolling 24h / 7d / 30d question counts, split by current ADMIN_USER_IDS."""
    cuts = (now_ts - 86400, now_ts - 7 * 86400, now_ts - 30 * 86400)
    admin_pred, admin_params = _admin_predicate(config.ADMIN_USER_IDS)
    row = conn.execute(
        f"""SELECT
              COUNT(*) FILTER (WHERE ts >= ?),
              COUNT(*) FILTER (WHERE ts >= ? AND {admin_pred}),
              COUNT(*) FILTER (WHERE ts >= ?),
              COUNT(*) FILTER (WHERE ts >= ? AND {admin_pred}),
              COUNT(*) FILTER (WHERE ts >= ?),
              COUNT(*) FILTER (WHERE ts >= ? AND {admin_pred})
            FROM query_log""",
        (
            cuts[0], cuts[0], *admin_params,
            cuts[1], cuts[1], *admin_params,
            cuts[2], cuts[2], *admin_params,
        ),
    ).fetchone()
    day, day_admin, week, week_admin, month, month_admin = (int(n or 0) for n in row)
    return {
        "questions_day": day,
        "questions_day_admin": day_admin,
        "questions_day_other": day - day_admin,
        "questions_week": week,
        "questions_week_admin": week_admin,
        "questions_week_other": week - week_admin,
        "questions_month": month,
        "questions_month_admin": month_admin,
        "questions_month_other": month - month_admin,
    }


def _latency_summary(values: list[int]) -> dict | None:
    """Mean, median ± sample std, min/max for durations in milliseconds."""
    if not values:
        return None
    return {
        "n": len(values),
        "mean_ms": float(statistics.mean(values)),
        "median_ms": float(statistics.median(values)),
        "std_ms": float(statistics.stdev(values)) if len(values) >= 2 else 0.0,
        "min_ms": float(min(values)),
        "max_ms": float(max(values)),
    }


def _push_ms(
    ts: int,
    ms: int | None,
    cuts: tuple[int, int, int],
    buckets: tuple[list[int], list[int], list[int]],
) -> None:
    if ms is None:
        return
    ms = int(ms)
    day, week, month = buckets
    if ts >= cuts[0]:
        day.append(ms)
    if ts >= cuts[1]:
        week.append(ms)
    month.append(ms)


def _latency_windows(conn: sqlite3.Connection, now_ts: int) -> dict:
    """Ask / search / LLM duration summaries for the same rolling windows as questions."""
    cuts = (now_ts - 86400, now_ts - 7 * 86400, now_ts - 30 * 86400)
    ask = ([], [], [])
    search = ([], [], [])
    llm = ([], [], [])
    rows = conn.execute(
        """SELECT ts, latency_ms, search_ms, llm_ms FROM query_log WHERE ts >= ?""",
        (cuts[2],),
    )
    for ts, latency_ms, search_ms, llm_ms in rows:
        _push_ms(ts, latency_ms, cuts, ask)
        _push_ms(ts, search_ms, cuts, search)
        _push_ms(ts, llm_ms, cuts, llm)
    out = {}
    for prefix, buckets in (
        ("latency", ask),
        ("search_latency", search),
        ("llm_latency", llm),
    ):
        day, week, month = buckets
        out[f"{prefix}_day"] = _latency_summary(day)
        out[f"{prefix}_week"] = _latency_summary(week)
        out[f"{prefix}_month"] = _latency_summary(month)
    return out


def stats(conn: sqlite3.Connection, now: int | None = None) -> dict:
    """Row counts, indexed message span, and asked-question windows.

    Question counts are rolling: last 24h / 7d / 30d from `now` (unix seconds).
    They come from query_log, so they are 0 when QUERY_LOG has always been off.
    Admin vs others uses the current ADMIN_USER_IDS; rows with no user_id
    (CLI / logs from before that column) count as others.
    Ask-time summaries (median ± sample std, min/max) use `latency_ms` from
    the same windows; database search and LLM request use mean ± sample std
    from `search_ms` / `llm_ms`. Missing when a window has no timed rows.
    last_user_ask is the latest non-admin query_log timestamp (same rules as
    the others split); None when QUERY_LOG has never recorded one.
    """
    def count(table: str) -> int:
        return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]

    first_ts, last_ts = conn.execute("SELECT MIN(ts), MAX(ts) FROM messages").fetchone()
    now_ts = int(time.time() if now is None else now)
    return {
        "messages": count("messages"),
        "windows": count("windows"),
        "embedded": count("message_vecs"),
        "chats": count("(SELECT DISTINCT chat_id FROM messages)"),
        "first_message": _iso_utc(first_ts),
        "last_message": _iso_utc(last_ts),
        "last_user_ask": _iso_utc(_last_non_admin_ask_ts(conn)),
        **_question_windows(conn, now_ts),
        **_latency_windows(conn, now_ts),
    }


def log_query(
    conn: sqlite3.Connection,
    *,
    question: str,
    chat_ids: list[int] | None,
    window_ids: list[int],
    cited_ids: list[int],
    latency_ms: int,
    model: str | None,
    user_id: int | None = None,
    search_ms: int | None = None,
    llm_ms: int | None = None,
    answer: str | None = None,
    abstain: bool = False,
) -> int | None:
    """Append one answered question. No-op when QUERY_LOG is off."""
    if not config.QUERY_LOG:
        return
    cursor = conn.execute(
        """INSERT INTO query_log
           (ts, question, chat_ids, window_ids, cited_ids, latency_ms,
            search_ms, llm_ms, model, user_id, answer, abstain)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            int(time.time()),
            question,
            json.dumps(chat_ids) if chat_ids is not None else None,
            json.dumps(window_ids),
            json.dumps(cited_ids),
            latency_ms,
            search_ms,
            llm_ms,
            model,
            user_id,
            answer,
            1 if abstain else 0,
        ),
    )
    conn.commit()
    return cursor.lastrowid


def report_wrong_source(conn: sqlite3.Connection, query_id: int, user_id: int) -> bool:
    if not config.QUERY_LOG:
        return False
    with conn:
        cursor = conn.execute(
            "UPDATE query_log SET wrong_source = 1 WHERE id = ? AND user_id = ?",
            (query_id, user_id),
        )
    return cursor.rowcount == 1


def retrieval_misses(conn: sqlite3.Connection, limit: int = 50) -> list[sqlite3.Row]:
    """Questions the log marks as a miss: the model abstained, or cited nothing.

    Empty `cited_ids` is ambiguous on rows written before `abstain` existed
    (a not-found, a paraphrase with no tag, or a bad retrieval). New rows set
    `abstain` when grounding replaced the answer or retrieval was empty.
    """
    return list(
        conn.execute(
            """
            SELECT ts, question, answer, abstain, wrong_source, cited_ids, window_ids
            FROM query_log
            WHERE wrong_source = 1 OR abstain = 1
               OR cited_ids IS NULL
               OR cited_ids = ''
               OR cited_ids = '[]'
            ORDER BY ts DESC, id DESC
            LIMIT ?
            """,
            (max(0, int(limit)),),
        )
    )


def save_review(
    conn: sqlite3.Connection,
    *,
    query_id: int,
    user_id: int,
    rating: int,
    comment: str | None = None,
    include_qa: bool = True,
    notify_admin_ids: list[int] | None = None,
) -> bool:
    """Persist a rating from the original asker. No-op when QUERY_LOG is off."""
    if not config.QUERY_LOG:
        return False
    rating = int(rating)
    if rating < 0 or rating > 5:
        return False
    row = conn.execute(
        "SELECT user_id FROM query_log WHERE id = ?", (int(query_id),)
    ).fetchone()
    if row is None or int(row[0]) != int(user_id):
        return False
    ts = int(time.time())
    with conn:
        conn.execute(
            """INSERT INTO answer_reviews
               (query_id, user_id, rating, comment, include_qa, ts)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(query_id, user_id) DO UPDATE SET
                 rating = excluded.rating,
                 comment = excluded.comment,
                 include_qa = excluded.include_qa,
                 ts = excluded.ts""",
            (
                int(query_id),
                int(user_id),
                rating,
                comment,
                1 if include_qa else 0,
                ts,
            ),
        )
        if notify_admin_ids:
            _queue_review_notifications(
                conn,
                query_id=int(query_id),
                user_id=int(user_id),
                rating=rating,
                comment=comment,
                include_qa=include_qa,
                admin_ids=notify_admin_ids,
            )
    return True


def get_query_for_review(
    conn: sqlite3.Connection, query_id: int, user_id: int
) -> sqlite3.Row | None:
    """Logged question row if it belongs to this asker."""
    return conn.execute(
        """SELECT id, user_id, question, answer, cited_ids, abstain
           FROM query_log WHERE id = ? AND user_id = ?""",
        (int(query_id), int(user_id)),
    ).fetchone()


def list_reviews(
    conn: sqlite3.Connection, *, limit: int = 20, offset: int = 0
) -> list[sqlite3.Row]:
    cap = max(0, min(int(limit), 100))
    off = max(0, int(offset))
    return list(
        conn.execute(
            """SELECT r.id AS review_id, r.query_id, r.user_id, r.rating, r.comment,
                      r.include_qa, r.ts, q.question, q.answer, q.chat_ids
               FROM answer_reviews r
               JOIN query_log q ON q.id = r.query_id
               ORDER BY r.ts DESC, r.id DESC
               LIMIT ? OFFSET ?""",
            (cap, off),
        )
    )


def review_count(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT COUNT(*) FROM answer_reviews").fetchone()
    return int(row[0] if row else 0)


def review_notify_fingerprint(
    rating: int, comment: str | None, include_qa: bool
) -> str:
    return f"{int(rating)}\n{1 if include_qa else 0}\n{comment or ''}"


def _queue_review_notifications(
    conn: sqlite3.Connection,
    *,
    query_id: int,
    user_id: int,
    rating: int,
    comment: str | None,
    include_qa: bool,
    admin_ids: list[int],
) -> None:
    """Record who still needs this review version. Caller holds the write transaction."""
    row = conn.execute(
        "SELECT id, ts FROM answer_reviews WHERE query_id = ? AND user_id = ?",
        (int(query_id), int(user_id)),
    ).fetchone()
    if row is None:
        return
    review_id = int(row["id"])
    review_ts = int(row["ts"])
    fingerprint = review_notify_fingerprint(rating, comment, include_qa)
    for admin_id in sorted({int(admin_id) for admin_id in admin_ids}):
        already = conn.execute(
            """SELECT 1 FROM review_notifications
               WHERE review_id = ? AND admin_id = ? AND sent = 1 AND fingerprint = ?
               LIMIT 1""",
            (review_id, admin_id, fingerprint),
        ).fetchone()
        conn.execute(
            """DELETE FROM review_notifications
               WHERE review_id = ? AND admin_id = ? AND sent = 0""",
            (review_id, admin_id),
        )
        conn.execute(
            """DELETE FROM review_notifications
               WHERE review_id = ? AND admin_id = ? AND review_ts = ?
                 AND fingerprint != ?""",
            (review_id, admin_id, review_ts, fingerprint),
        )
        if already:
            continue
        conn.execute(
            """INSERT INTO review_notifications
               (review_id, admin_id, review_ts, fingerprint, sent)
               VALUES (?, ?, ?, ?, 0)""",
            (review_id, admin_id, review_ts, fingerprint),
        )


def pending_review_notifications(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return list(
        conn.execute(
            """SELECT n.id, n.review_id, n.admin_id, n.review_ts, n.fingerprint,
                      r.query_id, r.user_id, r.rating, r.comment, r.include_qa, r.ts,
                      q.question, q.answer, q.chat_ids
               FROM review_notifications n
               JOIN answer_reviews r ON r.id = n.review_id
               JOIN query_log q ON q.id = r.query_id
               WHERE n.sent = 0
               ORDER BY n.id"""
        )
    )


def mark_review_notification_sent(conn: sqlite3.Connection, note_id: int) -> None:
    with conn:
        conn.execute(
            "UPDATE review_notifications SET sent = 1 WHERE id = ?",
            (int(note_id),),
        )


def get_pending_review_notification(
    conn: sqlite3.Connection, note_id: int
) -> sqlite3.Row | None:
    row = conn.execute(
        """SELECT n.id, n.review_id, n.admin_id, n.review_ts, n.fingerprint,
                  r.query_id, r.user_id, r.rating, r.comment, r.include_qa, r.ts,
                  q.question, q.answer, q.chat_ids
           FROM review_notifications n
           JOIN answer_reviews r ON r.id = n.review_id
           JOIN query_log q ON q.id = r.query_id
           WHERE n.id = ? AND n.sent = 0""",
        (int(note_id),),
    ).fetchone()
    return row


def review_notification_matches_review(row: sqlite3.Row) -> bool:
    """Queued obligation still matches the live review row (ts + payload)."""
    current_fp = review_notify_fingerprint(
        int(row["rating"]), row["comment"], bool(int(row["include_qa"]))
    )
    return (
        row["fingerprint"] == current_fp
        and int(row["review_ts"]) == int(row["ts"])
    )


def try_mark_review_notification_sent(
    conn: sqlite3.Connection,
    *,
    note_id: int,
    review_id: int,
    admin_id: int,
    fingerprint: str,
    review_ts: int,
) -> bool:
    with conn:
        cur = conn.execute(
            """UPDATE review_notifications SET sent = 1
               WHERE id = ? AND sent = 0 AND review_id = ? AND admin_id = ?
                 AND fingerprint = ? AND review_ts = ?""",
            (
                int(note_id),
                int(review_id),
                int(admin_id),
                fingerprint,
                int(review_ts),
            ),
        )
        return cur.rowcount > 0


def discard_review_notification(conn: sqlite3.Connection, note_id: int) -> None:
    with conn:
        conn.execute(
            "DELETE FROM review_notifications WHERE id = ? AND sent = 0",
            (int(note_id),),
        )


def discard_review_notifications_not_in_admins(
    conn: sqlite3.Connection, admin_ids: set[int]
) -> None:
    if not admin_ids:
        with conn:
            conn.execute("DELETE FROM review_notifications WHERE sent = 0")
        return
    placeholders = ",".join("?" * len(admin_ids))
    with conn:
        conn.execute(
            f"DELETE FROM review_notifications WHERE sent = 0 AND admin_id NOT IN ({placeholders})",
            tuple(sorted(admin_ids)),
        )


def get_dm_chat(conn: sqlite3.Connection, user_id: int) -> int | None:
    row = conn.execute("SELECT chat_id FROM dm_prefs WHERE user_id=?", (user_id,)).fetchone()
    return int(row[0]) if row else None


def set_dm_chat(conn: sqlite3.Connection, user_id: int, chat_id: int | None) -> None:
    if chat_id is None:
        conn.execute("DELETE FROM dm_prefs WHERE user_id=?", (user_id,))
    else:
        conn.execute(
            """INSERT INTO dm_prefs (user_id, chat_id) VALUES (?, ?)
               ON CONFLICT (user_id) DO UPDATE SET chat_id=excluded.chat_id""",
            (user_id, chat_id),
        )
    conn.commit()


def remap_chat_id(conn: sqlite3.Connection, old: int, new: int) -> int:
    """Move every row from `old` chat_id to `new`. Returns how many messages moved.

    Stitches a Telegram Desktop export (bare positive id) onto the Bot API id.
    If both already exist, overlapping message ids keep the destination row
    (live text wins); windows from both sides are kept so embeddings survive.
    """
    if old == new:
        return 0
    existed = conn.execute(
        "SELECT count(*) FROM messages WHERE chat_id=?", (old,)
    ).fetchone()[0]
    if not existed:
        return 0

    dest_msgs = conn.execute(
        "SELECT count(*) FROM messages WHERE chat_id=?", (new,)
    ).fetchone()[0]
    if dest_msgs == 0:
        conn.execute("UPDATE messages SET chat_id=? WHERE chat_id=?", (new, old))
    else:
        conn.execute(
            """INSERT INTO messages (chat_id, msg_id, reply_to, sender_id, sender, ts, text)
               SELECT ?, msg_id, reply_to, sender_id, sender, ts, text
               FROM messages WHERE chat_id=?
               ON CONFLICT (chat_id, msg_id) DO NOTHING""",
            (new, old),
        )
        conn.execute("DELETE FROM messages WHERE chat_id=?", (old,))

    conn.execute("UPDATE windows SET chat_id=? WHERE chat_id=?", (new, old))
    conn.execute("UPDATE dm_prefs SET chat_id=? WHERE chat_id=?", (new, old))

    old_wm = conn.execute(
        "SELECT last_indexed_msg_id FROM state WHERE chat_id=?", (old,)
    ).fetchone()
    new_wm = conn.execute(
        "SELECT last_indexed_msg_id FROM state WHERE chat_id=?", (new,)
    ).fetchone()
    if old_wm and not new_wm:
        conn.execute("UPDATE state SET chat_id=? WHERE chat_id=?", (new, old))
    elif old_wm and new_wm:
        conn.execute(
            "UPDATE state SET last_indexed_msg_id=? WHERE chat_id=?",
            (max(old_wm[0], new_wm[0]), new),
        )
        conn.execute("DELETE FROM state WHERE chat_id=?", (old,))
    else:
        conn.execute("DELETE FROM state WHERE chat_id=?", (old,))

    conn.commit()
    return existed


def get_user_lang(conn: sqlite3.Connection, user_id: int) -> str:
    row = conn.execute(
        "SELECT lang FROM user_prefs WHERE user_id=?", (user_id,)
    ).fetchone()
    if not row:
        return i18n.DEFAULT_LANG
    return i18n.normalize_lang(row[0])


def set_user_lang(conn: sqlite3.Connection, user_id: int, lang: str) -> str:
    lang = i18n.normalize_lang(lang)
    conn.execute(
        """INSERT INTO user_prefs (user_id, lang) VALUES (?, ?)
           ON CONFLICT (user_id) DO UPDATE SET lang=excluded.lang""",
        (user_id, lang),
    )
    conn.commit()
    return lang
