"""Tests for translation validation, context-aware idioms, offline safety, and caching."""

from __future__ import annotations

from pathlib import Path

from echolang.cache import TranslationCache
from echolang.config import EchoLangConfig
from echolang.database import DatabaseManager
from echolang.translator import TranslationEngine


def _make_engine(tmp_path: Path, monkeypatch) -> tuple[TranslationEngine, DatabaseManager]:
    monkeypatch.setenv("ECHOLANG_STORAGE_DIR", str(tmp_path / "storage"))
    cfg = EchoLangConfig()
    cfg.ensure_directories()
    db = DatabaseManager(cfg.db_path)
    cache = TranslationCache(db)
    return TranslationEngine(cfg, cache=cache), db


def test_context_idiom_and_ambiguity_analysis(tmp_path: Path, monkeypatch) -> None:
    engine, _ = _make_engine(tmp_path, monkeypatch)
    insight = engine.analyze_context(
        "I am feeling under the weather near the river bank.",
        context_hint="Medical",
        paraphrase_idioms=True,
    )
    assert len(insight.matched_idioms) == 1
    assert insight.matched_idioms[0]["phrase"] == "under the weather"
    assert any(a["term"] == "bank" for a in insight.ambiguous_terms)
    assert insight.applied_paraphrase is not None
    assert "unwell" in insight.applied_paraphrase.lower()


def test_never_silently_returns_untranslated_text(tmp_path: Path, monkeypatch) -> None:
    engine, _ = _make_engine(tmp_path, monkeypatch)

    # Mock OPUS-MT returning identical untranslated English text when translating to Spanish
    monkeypatch.setattr(
        engine,
        "_run_opus_mt_chunks",
        lambda **kwargs: ("This is an untranslated English sentence.", 0.9, [], "mock-v1"),
    )
    monkeypatch.setattr(
        engine,
        "_run_nllb_chunks",
        lambda **kwargs: ("This is an untranslated English sentence.", 0.9, [], "mock-v1"),
    )

    res = engine.translate(
        "This is an untranslated English sentence.",
        source_lang="en",
        target_lang="es",
        offline_override=False,
        use_cache=False,
    )
    assert res.success is False
    assert "untranslated" in res.error.lower() or "refusing" in res.error.lower()


def test_translation_pipeline_with_mocked_model_and_cache(tmp_path: Path, monkeypatch) -> None:
    engine, _ = _make_engine(tmp_path, monkeypatch)

    calls = {"count": 0}

    def fake_opus(**kwargs):
        calls["count"] += 1
        return "मुझे तुरंत डॉक्टर की ज़रूरत है।", 0.88, ["मुझे अभी चिकित्सक चाहिए।"], "mock-v1"

    monkeypatch.setattr(engine, "_get_hf_model_version", lambda model_id: "mock-v1")
    monkeypatch.setattr(engine, "_run_opus_mt_chunks", fake_opus)

    res1 = engine.translate(
        "I need a doctor immediately.",
        source_lang="en",
        target_lang="hi",
        offline_override=False,
    )
    assert res1.success is True
    assert res1.from_cache is False
    assert res1.confidence is not None
    assert res1.confidence.score is not None
    assert 0.0 <= res1.confidence.score <= 1.0
    assert "estimate" in res1.confidence.explanation.lower()
    assert len(res1.alternatives) == 1
    assert calls["count"] == 1

    # Second identical call must be served from SQLite cache without invoking model
    res2 = engine.translate(
        "I need a doctor immediately.",
        source_lang="en",
        target_lang="hi",
        offline_override=False,
    )
    assert res2.success is True
    assert res2.from_cache is True
    assert calls["count"] == 1


def test_offline_mode_uncached_model_fails_honestly(tmp_path: Path, monkeypatch) -> None:
    engine, _ = _make_engine(tmp_path, monkeypatch)
    res = engine.translate(
        "Hello world from EchoLang",
        source_lang="en",
        target_lang="hi",
        offline_override=True,
        use_cache=False,
    )
    assert res.success is False
    assert "offline" in res.error.lower() or "not" in res.error.lower()
