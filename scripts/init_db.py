"""Initialize the EchoLang 2.0 SQLite database and optionally seed sample data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from echolang.config import get_config
from echolang.database import DatabaseManager
from echolang.summaries import summarize_conversation


def init_and_seed(seed_samples: bool = True) -> None:
    cfg = get_config()
    db = DatabaseManager(cfg.db_path)

    if not seed_samples:
        print(f"Database initialized cleanly at {cfg.db_path}")
        return

    if not db.list_favorites():
        samples = [
            (
                "Hello, how can I help you today?",
                "नमस्ते, आज मैं आपकी क्या मदद कर सकता हूँ?",
                "en",
                "hi",
                "Greetings",
                "Polite daily greeting",
            ),
            (
                "Where is the nearest pharmacy?",
                "¿Dónde está la farmacia más cercana?",
                "en",
                "es",
                "Travel",
                "Asking for medical supplies",
            ),
            (
                "Please speak slowly, thank you.",
                "Veuillez parler lentement, merci.",
                "en",
                "fr",
                "Accessibility",
                "Helpful during voice conversations",
            ),
            (
                "I need vegetarian food without nuts.",
                "எனக்கு கொட்டைகள் இல்லாத சைவ உணவு தேவை.",
                "en",
                "ta",
                "Dining",
                "Dietary & allergy note",
            ),
        ]
        for src, tgt, sl, tl, cat, notes in samples:
            db.add_favorite(
                source_text=src,
                translated_text=tgt,
                source_lang=sl,
                target_lang=tl,
                category=cat,
                notes=notes,
            )

    if not db.list_history(limit=1):
        db.add_history(
            source_text="Welcome to EchoLang 2.0. Accessibility and communication belong to everyone.",
            translated_text="EchoLang 2.0 में आपका स्वागत है। सुगम्यता और संवाद सभी का अधिकार है।",
            source_lang="en",
            target_lang="hi",
            detected_lang="en",
            model_id="Helsinki-NLP/opus-mt-en-hi",
            backend="seed_sample",
            confidence_score=None,
            confidence_label="Unavailable",
            confidence_notes="Initial sample record seeded by init_db.py.",
            input_mode="text",
        )

    if not db.list_conversations(limit=1):
        cid = db.create_conversation("Sample Clinic Visit", "en", "hi")
        db.add_conversation_turn(
            conversation_id=cid,
            speaker="Speaker A",
            source_lang="en",
            target_lang="hi",
            source_text="Hello, I have had a mild fever since yesterday evening. Should I take any medicine?",
            translated_text="नमस्ते, मुझे कल शाम से हल्का बुखार है। क्या मुझे कोई दवा लेनी चाहिए?",
        )
        db.add_conversation_turn(
            conversation_id=cid,
            speaker="Speaker B",
            source_lang="hi",
            target_lang="en",
            source_text="कृपया अपना तापमान जांचें और खूब पानी पिएं। हम अभी डॉक्टर से बात करेंगे।",
            translated_text="Please check your temperature and drink plenty of water. We will speak with the doctor right now.",
        )
        turns = db.get_conversation_turns(cid)
        summary = summarize_conversation(turns, config=cfg, use_abstractive_if_cached=False)
        db.save_conversation_summary(cid, summary.summary_text, summary.key_points)

    print(f"Database initialized and seeded at {cfg.db_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Initialize EchoLang 2.0 SQLite database.")
    parser.add_argument("--no-seed", action="store_true", help="Create schema only without sample rows.")
    args = parser.parse_args()
    init_and_seed(seed_samples=not args.no_seed)
