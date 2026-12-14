"""Model-version-aware SQLite translation cache for EchoLang 2.0."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from echolang.database import DatabaseManager, utc_now_iso


@dataclass
class CachedTranslation:
    cache_key: str
    source_text: str
    translated_text: str
    source_lang: str
    target_lang: str
    model_id: str
    model_version: str
    backend: str
    confidence_score: float | None
    confidence_label: str | None
    confidence_notes: str | None
    alternatives: list[str]
    hit_count: int


def make_cache_key(
    *,
    source_text: str,
    source_lang: str,
    target_lang: str,
    model_id: str,
    model_version: str,
) -> str:
    """Create a deterministic cache key incorporating model ID and version."""
    payload = "|".join(
        [
            source_lang.strip().lower(),
            target_lang.strip().lower(),
            model_id.strip(),
            model_version.strip(),
            source_text.strip(),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class TranslationCache:
    """Persistent translation cache backed by SQLite."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def get(
        self,
        *,
        source_text: str,
        source_lang: str,
        target_lang: str,
        model_id: str,
        model_version: str,
    ) -> CachedTranslation | None:
        key = make_cache_key(
            source_text=source_text,
            source_lang=source_lang,
            target_lang=target_lang,
            model_id=model_id,
            model_version=model_version,
        )
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM translation_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if not row:
                return None
            conn.execute(
                """
                UPDATE translation_cache
                SET hit_count = hit_count + 1, last_accessed_at = ?
                WHERE cache_key = ?
                """,
                (utc_now_iso(), key),
            )
            try:
                alternatives = json.loads(row["alternatives_json"] or "[]")
            except json.JSONDecodeError:
                alternatives = []
            return CachedTranslation(
                cache_key=row["cache_key"],
                source_text=row["source_text"],
                translated_text=row["translated_text"],
                source_lang=row["source_lang"],
                target_lang=row["target_lang"],
                model_id=row["model_id"],
                model_version=row["model_version"],
                backend=row["backend"],
                confidence_score=row["confidence_score"],
                confidence_label=row["confidence_label"],
                confidence_notes=row["confidence_notes"],
                alternatives=alternatives,
                hit_count=int(row["hit_count"]) + 1,
            )

    def put(
        self,
        *,
        source_text: str,
        translated_text: str,
        source_lang: str,
        target_lang: str,
        model_id: str,
        model_version: str,
        backend: str,
        confidence_score: float | None = None,
        confidence_label: str | None = None,
        confidence_notes: str | None = None,
        alternatives: list[str] | None = None,
    ) -> str:
        key = make_cache_key(
            source_text=source_text,
            source_lang=source_lang,
            target_lang=target_lang,
            model_id=model_id,
            model_version=model_version,
        )
        now = utc_now_iso()
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO translation_cache (
                    cache_key, source_text, translated_text, source_lang, target_lang,
                    model_id, model_version, backend, confidence_score,
                    confidence_label, confidence_notes, alternatives_json,
                    hit_count, created_at, last_accessed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    translated_text = excluded.translated_text,
                    confidence_score = excluded.confidence_score,
                    confidence_label = excluded.confidence_label,
                    confidence_notes = excluded.confidence_notes,
                    alternatives_json = excluded.alternatives_json,
                    last_accessed_at = excluded.last_accessed_at
                """,
                (
                    key,
                    source_text.strip(),
                    translated_text,
                    source_lang,
                    target_lang,
                    model_id,
                    model_version,
                    backend,
                    confidence_score,
                    confidence_label,
                    confidence_notes,
                    json.dumps(alternatives or []),
                    now,
                    now,
                ),
            )
        return key

    def invalidate_model(self, model_id: str, keep_version: str | None = None) -> int:
        """Remove stale cache entries for a model when its version changes."""
        with self.db.connect() as conn:
            if keep_version is None:
                cur = conn.execute(
                    "DELETE FROM translation_cache WHERE model_id = ?", (model_id,)
                )
            else:
                cur = conn.execute(
                    "DELETE FROM translation_cache WHERE model_id = ? AND model_version != ?",
                    (model_id, keep_version),
                )
            return cur.rowcount

    def clear_all(self) -> int:
        with self.db.connect() as conn:
            cur = conn.execute("DELETE FROM translation_cache")
            return cur.rowcount

    def stats(self) -> dict[str, Any]:
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS entries,
                       COALESCE(SUM(hit_count), 0) AS total_hits
                FROM translation_cache
                """
            ).fetchone()
            models = conn.execute(
                """
                SELECT model_id, model_version, COUNT(*) AS entries
                FROM translation_cache
                GROUP BY model_id, model_version
                ORDER BY entries DESC
                """
            ).fetchall()
            return {
                "entries": int(row["entries"]),
                "total_hits": int(row["total_hits"]),
                "by_model": [dict(m) for m in models],
            }
