"""SQLite persistence layer for EchoLang 2.0."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS audio_metadata (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    file_path TEXT NOT NULL,
    lang_code TEXT NOT NULL,
    tts_engine TEXT NOT NULL,
    voice_name TEXT NOT NULL DEFAULT 'default',
    playback_speed REAL NOT NULL DEFAULT 1.0,
    tts_slow INTEGER NOT NULL DEFAULT 0,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    duration_sec REAL,
    text_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS translation_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_text TEXT NOT NULL,
    translated_text TEXT NOT NULL,
    source_lang TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    detected_lang TEXT,
    model_id TEXT,
    backend TEXT,
    confidence_score REAL,
    confidence_label TEXT,
    confidence_notes TEXT,
    input_mode TEXT NOT NULL DEFAULT 'text',
    audio_id INTEGER,
    created_at TEXT NOT NULL,
    FOREIGN KEY (audio_id) REFERENCES audio_metadata(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_history_created ON translation_history(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_history_langs ON translation_history(source_lang, target_lang);

CREATE TABLE IF NOT EXISTS favorite_phrases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_text TEXT NOT NULL,
    translated_text TEXT NOT NULL,
    source_lang TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'General',
    notes TEXT NOT NULL DEFAULT '',
    use_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_favorites_cat ON favorite_phrases(category);

CREATE TABLE IF NOT EXISTS translation_cache (
    cache_key TEXT PRIMARY KEY,
    source_text TEXT NOT NULL,
    translated_text TEXT NOT NULL,
    source_lang TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    backend TEXT NOT NULL,
    confidence_score REAL,
    confidence_label TEXT,
    confidence_notes TEXT,
    alternatives_json TEXT NOT NULL DEFAULT '[]',
    hit_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    last_accessed_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cache_model ON translation_cache(model_id, model_version);

CREATE TABLE IF NOT EXISTS user_preferences (
    pref_key TEXT PRIMARY KEY,
    pref_value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    lang_a TEXT NOT NULL,
    lang_b TEXT NOT NULL,
    summary_text TEXT NOT NULL DEFAULT '',
    key_points_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversation_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL,
    speaker TEXT NOT NULL,
    source_lang TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    source_text TEXT NOT NULL,
    translated_text TEXT NOT NULL,
    audio_path TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS learning_progress (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    target_lang TEXT NOT NULL,
    activity_type TEXT NOT NULL,
    score REAL NOT NULL,
    total REAL NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
"""


DEFAULT_PREFERENCES: dict[str, Any] = {
    "default_source_lang": "auto",
    "default_target_lang": "hi",
    "offline_mode": False,
    "tts_engine": "auto",
    "tts_accent": "com",
    "tts_slow": False,
    "playback_speed": 1.0,
    "auto_play_audio": False,
    "high_contrast": False,
    "font_scale": 1.0,
    "large_buttons": False,
    "keyboard_hints": True,
    "voice_navigation": False,
    "piper_voice": "",
    "pyttsx3_voice": "",
    "compute_roundtrip_confidence": False,
}


class DatabaseManager:
    """Thread-safe SQLite manager with parameterized queries."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create tables, indexes, and seed default user preferences."""
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            now = utc_now_iso()
            for key, value in DEFAULT_PREFERENCES.items():
                conn.execute(
                    """
                    INSERT OR IGNORE INTO user_preferences (pref_key, pref_value, updated_at)
                    VALUES (?, ?, ?)
                    """,
                    (key, json.dumps(value), now),
                )

    # --- Audio Metadata ---
    def insert_audio_metadata(
        self,
        *,
        filename: str,
        file_path: str,
        lang_code: str,
        tts_engine: str,
        voice_name: str,
        playback_speed: float,
        tts_slow: bool,
        file_size_bytes: int,
        duration_sec: float | None,
        text_hash: str,
    ) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO audio_metadata (
                    filename, file_path, lang_code, tts_engine, voice_name,
                    playback_speed, tts_slow, file_size_bytes, duration_sec,
                    text_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    filename,
                    file_path,
                    lang_code,
                    tts_engine,
                    voice_name,
                    float(playback_speed),
                    1 if tts_slow else 0,
                    int(file_size_bytes),
                    duration_sec,
                    text_hash,
                    utc_now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def get_audio_metadata(self, audio_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM audio_metadata WHERE id = ?", (audio_id,)).fetchone()
            return dict(row) if row else None

    # --- Translation History ---
    def add_history(
        self,
        *,
        source_text: str,
        translated_text: str,
        source_lang: str,
        target_lang: str,
        detected_lang: str | None = None,
        model_id: str | None = None,
        backend: str | None = None,
        confidence_score: float | None = None,
        confidence_label: str | None = None,
        confidence_notes: str | None = None,
        input_mode: str = "text",
        audio_id: int | None = None,
    ) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO translation_history (
                    source_text, translated_text, source_lang, target_lang,
                    detected_lang, model_id, backend, confidence_score,
                    confidence_label, confidence_notes, input_mode, audio_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_text,
                    translated_text,
                    source_lang,
                    target_lang,
                    detected_lang,
                    model_id,
                    backend,
                    confidence_score,
                    confidence_label,
                    confidence_notes,
                    input_mode,
                    audio_id,
                    utc_now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def attach_audio_to_history(self, history_id: int, audio_id: int) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE translation_history SET audio_id = ? WHERE id = ?",
                (audio_id, history_id),
            )

    def list_history(
        self,
        *,
        search: str = "",
        source_lang: str = "",
        target_lang: str = "",
        input_mode: str = "",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        query = """
            SELECT h.*, a.filename AS audio_filename, a.file_path AS audio_path,
                   a.tts_engine AS audio_engine, a.playback_speed AS audio_speed
            FROM translation_history h
            LEFT JOIN audio_metadata a ON h.audio_id = a.id
            WHERE 1=1
        """
        params: list[Any] = []
        if search.strip():
            like = f"%{search.strip()}%"
            query += " AND (h.source_text LIKE ? OR h.translated_text LIKE ?)"
            params.extend([like, like])
        if source_lang and source_lang != "all":
            query += " AND h.source_lang = ?"
            params.append(source_lang)
        if target_lang and target_lang != "all":
            query += " AND h.target_lang = ?"
            params.append(target_lang)
        if input_mode and input_mode != "all":
            query += " AND h.input_mode = ?"
            params.append(input_mode)
        query += " ORDER BY h.id DESC LIMIT ?"
        params.append(int(limit))

        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def delete_history_item(self, history_id: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM translation_history WHERE id = ?", (history_id,))
            return cur.rowcount > 0

    def clear_history(self) -> int:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM translation_history")
            return cur.rowcount

    # --- Favorite Phrases ---
    def add_favorite(
        self,
        *,
        source_text: str,
        translated_text: str,
        source_lang: str,
        target_lang: str,
        category: str = "General",
        notes: str = "",
    ) -> int:
        now = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO favorite_phrases (
                    source_text, translated_text, source_lang, target_lang,
                    category, notes, use_count, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    source_text,
                    translated_text,
                    source_lang,
                    target_lang,
                    category.strip() or "General",
                    notes.strip(),
                    now,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def list_favorites(
        self,
        *,
        search: str = "",
        category: str = "",
        target_lang: str = "",
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM favorite_phrases WHERE 1=1"
        params: list[Any] = []
        if search.strip():
            like = f"%{search.strip()}%"
            query += " AND (source_text LIKE ? OR translated_text LIKE ? OR notes LIKE ?)"
            params.extend([like, like, like])
        if category and category != "All":
            query += " AND category = ?"
            params.append(category)
        if target_lang and target_lang != "all":
            query += " AND target_lang = ?"
            params.append(target_lang)
        query += " ORDER BY use_count DESC, updated_at DESC"
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def list_favorite_categories(self) -> list[str]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT category FROM favorite_phrases ORDER BY category ASC"
            ).fetchall()
            return [str(r["category"]) for r in rows]

    def update_favorite(
        self,
        favorite_id: int,
        *,
        source_text: str,
        translated_text: str,
        category: str,
        notes: str,
    ) -> bool:
        with self.connect() as conn:
            cur = conn.execute(
                """
                UPDATE favorite_phrases
                SET source_text = ?, translated_text = ?, category = ?, notes = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    source_text,
                    translated_text,
                    category.strip() or "General",
                    notes.strip(),
                    utc_now_iso(),
                    favorite_id,
                ),
            )
            return cur.rowcount > 0

    def increment_favorite_use(self, favorite_id: int) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE favorite_phrases SET use_count = use_count + 1, updated_at = ? WHERE id = ?",
                (utc_now_iso(), favorite_id),
            )

    def delete_favorite(self, favorite_id: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM favorite_phrases WHERE id = ?", (favorite_id,))
            return cur.rowcount > 0

    # --- Preferences ---
    def get_preferences(self) -> dict[str, Any]:
        prefs = dict(DEFAULT_PREFERENCES)
        with self.connect() as conn:
            rows = conn.execute("SELECT pref_key, pref_value FROM user_preferences").fetchall()
            for row in rows:
                try:
                    prefs[row["pref_key"]] = json.loads(row["pref_value"])
                except json.JSONDecodeError:
                    prefs[row["pref_key"]] = row["pref_value"]
        return prefs

    def set_preference(self, key: str, value: Any) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO user_preferences (pref_key, pref_value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(pref_key) DO UPDATE SET
                    pref_value = excluded.pref_value,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value), utc_now_iso()),
            )

    def set_preferences(self, updates: dict[str, Any]) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            for key, value in updates.items():
                conn.execute(
                    """
                    INSERT INTO user_preferences (pref_key, pref_value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(pref_key) DO UPDATE SET
                        pref_value = excluded.pref_value,
                        updated_at = excluded.updated_at
                    """,
                    (key, json.dumps(value), now),
                )

    # --- Conversations & Summaries ---
    def create_conversation(self, title: str, lang_a: str, lang_b: str) -> int:
        now = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO conversations (title, lang_a, lang_b, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (title.strip() or "Live Conversation", lang_a, lang_b, now, now),
            )
            return int(cur.lastrowid)

    def add_conversation_turn(
        self,
        *,
        conversation_id: int,
        speaker: str,
        source_lang: str,
        target_lang: str,
        source_text: str,
        translated_text: str,
        audio_path: str = "",
    ) -> int:
        now = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO conversation_turns (
                    conversation_id, speaker, source_lang, target_lang,
                    source_text, translated_text, audio_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    speaker,
                    source_lang,
                    target_lang,
                    source_text,
                    translated_text,
                    audio_path,
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
            return int(cur.lastrowid)

    def list_conversations(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*, COUNT(t.id) AS turn_count
                FROM conversations c
                LEFT JOIN conversation_turns t ON c.id = t.conversation_id
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_conversation_turns(self, conversation_id: int) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM conversation_turns
                WHERE conversation_id = ?
                ORDER BY id ASC
                """,
                (conversation_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_conversation_summary(
        self, conversation_id: int, summary_text: str, key_points: list[str]
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE conversations
                SET summary_text = ?, key_points_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (summary_text, json.dumps(key_points), utc_now_iso(), conversation_id),
            )

    def delete_conversation(self, conversation_id: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
            return cur.rowcount > 0

    # --- Learning Progress ---
    def record_learning_score(
        self,
        *,
        target_lang: str,
        activity_type: str,
        score: float,
        total: float,
        details: dict[str, Any] | None = None,
    ) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO learning_progress (
                    target_lang, activity_type, score, total, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    target_lang,
                    activity_type,
                    float(score),
                    float(total),
                    json.dumps(details or {}),
                    utc_now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def list_learning_progress(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM learning_progress ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Dashboard Stats ---
    def get_dashboard_stats(self) -> dict[str, Any]:
        with self.connect() as conn:
            total_translations = conn.execute(
                "SELECT COUNT(*) AS cnt FROM translation_history"
            ).fetchone()["cnt"]
            total_favorites = conn.execute(
                "SELECT COUNT(*) AS cnt FROM favorite_phrases"
            ).fetchone()["cnt"]
            total_audio = conn.execute(
                "SELECT COUNT(*) AS cnt FROM audio_metadata"
            ).fetchone()["cnt"]
            cache_rows = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(hit_count), 0) AS hits FROM translation_cache"
            ).fetchone()
            lang_breakdown = conn.execute(
                """
                SELECT target_lang, COUNT(*) AS cnt
                FROM translation_history
                GROUP BY target_lang
                ORDER BY cnt DESC
                LIMIT 8
                """
            ).fetchall()
            mode_breakdown = conn.execute(
                """
                SELECT input_mode, COUNT(*) AS cnt
                FROM translation_history
                GROUP BY input_mode
                ORDER BY cnt DESC
                """
            ).fetchall()
            return {
                "total_translations": int(total_translations),
                "total_favorites": int(total_favorites),
                "total_audio_files": int(total_audio),
                "cache_entries": int(cache_rows["cnt"]),
                "cache_hits": int(cache_rows["hits"]),
                "language_breakdown": [dict(r) for r in lang_breakdown],
                "mode_breakdown": [dict(r) for r in mode_breakdown],
            }
