"""Tests for SQLite persistence and model-version-aware translation caching."""

from __future__ import annotations

from pathlib import Path

from echolang.cache import TranslationCache
from echolang.database import DatabaseManager


def test_history_favorites_audio_and_prefs(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "test.db")
    prefs = db.get_preferences()
    assert prefs["default_target_lang"] == "hi"

    db.set_preferences({"high_contrast": True, "font_scale": 1.25})
    updated = db.get_preferences()
    assert updated["high_contrast"] is True
    assert updated["font_scale"] == 1.25

    audio_id = db.insert_audio_metadata(
        filename="sample.mp3",
        file_path=str(tmp_path / "sample.mp3"),
        lang_code="hi",
        tts_engine="gtts",
        voice_name="gTTS (com)",
        playback_speed=1.0,
        tts_slow=False,
        file_size_bytes=2048,
        duration_sec=1.5,
        text_hash="abc123",
    )
    hid = db.add_history(
        source_text="Hello friend",
        translated_text="नमस्ते मित्र",
        source_lang="en",
        target_lang="hi",
        input_mode="text",
        audio_id=audio_id,
    )
    rows = db.list_history(search="friend", target_lang="hi")
    assert len(rows) == 1
    assert rows[0]["audio_filename"] == "sample.mp3"

    fid = db.add_favorite(
        source_text="Thank you",
        translated_text="धन्यवाद",
        source_lang="en",
        target_lang="hi",
        category="Politeness",
    )
    db.increment_favorite_use(fid)
    db.update_favorite(
        fid,
        source_text="Thank you very much",
        translated_text="बहुत धन्यवाद",
        category="Politeness",
        notes="Formal",
    )
    favs = db.list_favorites(category="Politeness")
    assert len(favs) == 1
    assert favs[0]["use_count"] == 1
    assert favs[0]["notes"] == "Formal"

    assert db.delete_history_item(hid) is True
    assert db.delete_favorite(fid) is True


def test_translation_cache_version_invalidation(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "cache.db")
    cache = TranslationCache(db)

    cache.put(
        source_text="Good morning",
        translated_text="सुप्रभात",
        source_lang="en",
        target_lang="hi",
        model_id="Helsinki-NLP/opus-mt-en-hi",
        model_version="v1",
        backend="opus_mt",
        confidence_score=0.85,
        confidence_label="High",
        alternatives=["नमस्ते"],
    )

    hit = cache.get(
        source_text="Good morning",
        source_lang="en",
        target_lang="hi",
        model_id="Helsinki-NLP/opus-mt-en-hi",
        model_version="v1",
    )
    assert hit is not None
    assert hit.translated_text == "सुप्रभात"
    assert hit.hit_count == 1

    # Different model version must NOT return stale entry
    miss = cache.get(
        source_text="Good morning",
        source_lang="en",
        target_lang="hi",
        model_id="Helsinki-NLP/opus-mt-en-hi",
        model_version="v2",
    )
    assert miss is None

    removed = cache.invalidate_model("Helsinki-NLP/opus-mt-en-hi", keep_version="v2")
    assert removed == 1
    assert cache.stats()["entries"] == 0
