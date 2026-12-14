"""Tests for emergency packs, language learning, conversation summaries, and voice navigation."""

from __future__ import annotations

import json
from pathlib import Path

from echolang.accessibility import parse_voice_command
from echolang.config import EchoLangConfig
from echolang.database import DatabaseManager
from echolang.emergency import EmergencyPackManager
from echolang.learning import LanguageLearningManager
from echolang.summaries import format_summary_markdown, summarize_conversation


def test_emergency_pack_filtering_and_export(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ECHOLANG_STORAGE_DIR", str(tmp_path / "storage"))
    cfg = EchoLangConfig()
    cfg.ensure_directories()
    mgr = EmergencyPackManager(cfg)

    all_phrases = mgr.list_phrases()
    assert len(all_phrases) >= 8
    med = mgr.list_phrases(category_id="medical", search="doctor")
    assert len(med) == 1
    assert med[0].get_translation("hi") is not None

    exported = json.loads(mgr.export_offline_pack_json("ta").decode("utf-8"))
    assert exported["target_lang"] == "ta"
    assert len(exported["phrases"]) == len(all_phrases)


def test_learning_quiz_and_pronunciation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ECHOLANG_STORAGE_DIR", str(tmp_path / "storage"))
    cfg = EchoLangConfig()
    cfg.ensure_directories()
    db = DatabaseManager(cfg.db_path)
    learning = LanguageLearningManager(cfg, db)

    quiz = learning.build_quiz("hi", num_questions=4, seed=1)
    assert len(quiz) == 4
    assert all(q.correct_target in q.options for q in quiz)

    ev_good = learning.evaluate_pronunciation(
        recognized_text="Namaste",
        expected_target="नमस्ते",
        transliteration="Namaste",
    )
    assert ev_good.score_pct == 100

    learning.save_score(target_lang="hi", activity_type="quiz", score=4, total=4)
    assert len(db.list_learning_progress()) == 1


def test_conversation_summarization() -> None:
    turns = [
        {
            "speaker": "Speaker A",
            "source_lang": "en",
            "target_lang": "hi",
            "source_text": "Hello, I need an appointment with the doctor tomorrow at 10 AM.",
            "translated_text": "नमस्ते, मुझे कल सुबह 10 बजे डॉक्टर से अपॉइंटमेंट चाहिए।",
        },
        {
            "speaker": "Speaker B",
            "source_lang": "hi",
            "target_lang": "en",
            "source_text": "कृपया अपना पहचान पत्र साथ लाएं। क्या आपको कोई एलर्जी है?",
            "translated_text": "Please bring your ID card. Do you have any allergies?",
        },
    ]
    summary = summarize_conversation(turns)
    assert summary.summary_text
    assert len(summary.key_points) >= 1
    assert len(summary.questions_asked) == 1
    assert summary.speaker_stats == {"Speaker A": 1, "Speaker B": 1}

    md = format_summary_markdown(
        title="Clinic",
        lang_a="en",
        lang_b="hi",
        summary=summary,
        turns=turns,
    )
    assert "# EchoLang 2.0 Conversation Summary: Clinic" in md


def test_voice_navigation_parser() -> None:
    nav = parse_voice_command("Please open emergency mode now")
    assert nav.matched is True
    assert nav.action_type == "navigate"
    assert nav.target_value == "Emergency Mode"

    hc = parse_voice_command("Enable high contrast")
    assert hc.matched is True
    assert hc.target_value == {"high_contrast": True}

    font = parse_voice_command("Increase font size")
    assert font.matched is True
    assert font.target_value == {"font_delta": 0.15}
