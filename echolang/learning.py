"""Language learning decks, interactive quizzes, and Whisper pronunciation feedback."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from echolang.config import EchoLangConfig
from echolang.database import DatabaseManager
from echolang.utils import normalized_text_similarity


@dataclass
class QuizQuestion:
    prompt_en: str
    correct_target: str
    transliteration: str
    options: list[str]


@dataclass
class PronunciationEvaluation:
    score_pct: int
    similarity: float
    recognized_text: str
    expected_text: str
    feedback: str


class LanguageLearningManager:
    """Provides vocabulary, sentence exercises, quizzes, and pronunciation checks."""

    def __init__(self, config: EchoLangConfig, db: DatabaseManager) -> None:
        self.deck_path: Path = config.data_dir / "language_learning.json"
        self.db = db
        self._decks: dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        if not self.deck_path.exists():
            self._decks = {}
            return
        try:
            payload = json.loads(self.deck_path.read_text(encoding="utf-8"))
            self._decks = payload.get("decks", {})
        except Exception:
            self._decks = {}

    def supported_deck_languages(self) -> list[str]:
        return list(self._decks.keys())

    def get_vocabulary(self, lang_code: str) -> list[dict[str, str]]:
        deck = self._decks.get(lang_code.lower(), {})
        return list(deck.get("vocabulary", []))

    def get_sentences(self, lang_code: str) -> list[dict[str, str]]:
        deck = self._decks.get(lang_code.lower(), {})
        return list(deck.get("sentences", []))

    def build_quiz(self, lang_code: str, num_questions: int = 4, seed: int | None = None) -> list[QuizQuestion]:
        vocab = self.get_vocabulary(lang_code)
        if len(vocab) < 2:
            return []
        rng = random.Random(seed)
        sampled = vocab if len(vocab) <= num_questions else rng.sample(vocab, num_questions)
        all_targets = [item["target"] for item in vocab]
        questions: list[QuizQuestion] = []
        for item in sampled:
            distractors = [t for t in all_targets if t != item["target"]]
            rng.shuffle(distractors)
            options = [item["target"]] + distractors[:3]
            rng.shuffle(options)
            questions.append(
                QuizQuestion(
                    prompt_en=item["en"],
                    correct_target=item["target"],
                    transliteration=item.get("transliteration", ""),
                    options=options,
                )
            )
        return questions

    def evaluate_pronunciation(
        self,
        *,
        recognized_text: str,
        expected_target: str,
        transliteration: str = "",
    ) -> PronunciationEvaluation:
        """Compare Whisper-transcribed speech against target phrase or transliteration."""
        rec = (recognized_text or "").strip()
        if not rec:
            return PronunciationEvaluation(
                score_pct=0,
                similarity=0.0,
                recognized_text="",
                expected_text=expected_target,
                feedback="No speech recognized. Speak clearly closer to the microphone and retry.",
            )

        sim_native = normalized_text_similarity(rec, expected_target)
        sim_translit = (
            normalized_text_similarity(rec, transliteration) if transliteration else 0.0
        )
        best_sim = max(sim_native, sim_translit)
        score_pct = int(round(best_sim * 100))

        if score_pct >= 80:
            feedback = "Strong match! Your pronunciation closely matched the target phrase."
        elif score_pct >= 50:
            feedback = "Good attempt! Listen to the reference audio at 0.75x speed and try once more."
        else:
            feedback = (
                "Keep practicing. Note that ASR accuracy can vary for short regional words; "
                "listen slowly and articulate each syllable."
            )

        return PronunciationEvaluation(
            score_pct=score_pct,
            similarity=round(best_sim, 3),
            recognized_text=rec,
            expected_text=expected_target,
            feedback=feedback,
        )

    def save_score(
        self,
        *,
        target_lang: str,
        activity_type: str,
        score: float,
        total: float,
        details: dict[str, Any] | None = None,
    ) -> int:
        return self.db.record_learning_score(
            target_lang=target_lang,
            activity_type=activity_type,
            score=score,
            total=total,
            details=details,
        )
