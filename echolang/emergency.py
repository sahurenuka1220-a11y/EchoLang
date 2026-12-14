"""Offline-accessible multilingual emergency phrase packs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from echolang.config import EchoLangConfig


@dataclass(frozen=True)
class EmergencyPhrase:
    phrase_id: str
    category_id: str
    category_title: str
    icon: str
    english_text: str
    translations: dict[str, str]

    def get_translation(self, lang_code: str) -> str | None:
        return self.translations.get(lang_code.lower())


class EmergencyPackManager:
    """Loads and searches offline-ready emergency communication packs."""

    def __init__(self, config: EchoLangConfig) -> None:
        self.pack_path: Path = config.data_dir / "emergency_phrases.json"
        self._categories: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.pack_path.exists():
            self._categories = []
            return
        try:
            payload = json.loads(self.pack_path.read_text(encoding="utf-8"))
            self._categories = payload.get("categories", [])
        except Exception:
            self._categories = []

    def list_categories(self) -> list[dict[str, str]]:
        return [
            {
                "id": str(cat.get("id", "")),
                "title": str(cat.get("title", "General")),
                "icon": str(cat.get("icon", "🚨")),
            }
            for cat in self._categories
        ]

    def list_phrases(
        self, *, category_id: str = "all", search: str = ""
    ) -> list[EmergencyPhrase]:
        q = search.strip().lower()
        results: list[EmergencyPhrase] = []
        for cat in self._categories:
            cid = str(cat.get("id", ""))
            if category_id != "all" and cid != category_id:
                continue
            ctitle = str(cat.get("title", "General"))
            cicon = str(cat.get("icon", "🚨"))
            for item in cat.get("phrases", []):
                en_text = str(item.get("en", ""))
                translations = {
                    str(k).lower(): str(v) for k, v in item.get("translations", {}).items()
                }
                if q:
                    haystack = " ".join([en_text.lower(), *[v.lower() for v in translations.values()]])
                    if q not in haystack:
                        continue
                results.append(
                    EmergencyPhrase(
                        phrase_id=str(item.get("id", "")),
                        category_id=cid,
                        category_title=ctitle,
                        icon=cicon,
                        english_text=en_text,
                        translations=translations,
                    )
                )
        return results

    def export_offline_pack_json(self, target_lang: str) -> bytes:
        """Export a self-contained JSON emergency pack for a target language."""
        phrases = self.list_phrases()
        pack = {
            "app": "EchoLang 2.0 Emergency Offline Pack",
            "target_lang": target_lang,
            "phrases": [
                {
                    "id": p.phrase_id,
                    "category": p.category_title,
                    "en": p.english_text,
                    "translation": p.get_translation(target_lang) or "",
                }
                for p in phrases
            ],
        }
        return json.dumps(pack, ensure_ascii=False, indent=2).encode("utf-8")
