"""Generate sample test documents, signage image, and WAV audio in data/samples/."""

from __future__ import annotations

import math
import struct
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def generate_all_samples() -> None:
    samples_dir = ROOT / "data" / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    sample_text = (
        "EchoLang 2.0 Accessibility Brief\n\n"
        "Public transportation stations should display clear multilingual signage for arrivals, "
        "emergency exits, and ticket counters. Please contact the help desk if you need wheelchair "
        "assistance or audio guidance."
    )

    # 1. Sample TXT
    (samples_dir / "sample_document.txt").write_text(sample_text, encoding="utf-8")

    # 2. Sample DOCX
    from docx import Document

    doc = Document()
    doc.add_heading("EchoLang 2.0 Sample Medical Intake Form", level=1)
    doc.add_paragraph(
        "Patient Name: Sample Visitor. Please bring your prescription and report any medication allergies "
        "before your consultation."
    )
    doc.add_paragraph("Emergency Helpline: Dial 112 for immediate assistance.")
    doc.save(str(samples_dir / "sample_document.docx"))

    # 3. Sample PDF
    import pymupdf

    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text(
        (54, 72),
        "EchoLang 2.0 Sample Travel Notice\n\n"
        "Platform 3 departures for New Delhi and Mumbai are on schedule.\n"
        "Please keep your luggage attended at all times.",
        fontsize=12,
    )
    pdf.save(str(samples_dir / "sample_document.pdf"))
    pdf.close()

    # 4. Sample Signage Image for OCR
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (900, 320), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font_lg = ImageFont.truetype("arial.ttf", 44)
        font_sm = ImageFont.truetype("arial.ttf", 30)
    except OSError:
        font_lg = ImageFont.load_default()
        font_sm = ImageFont.load_default()

    draw.rectangle([(20, 20), (880, 300)], outline=(15, 23, 42), width=4)
    draw.text((55, 65), "RAILWAY HELP DESK", fill=(15, 23, 42), font=font_lg)
    draw.text((55, 145), "EXIT & ACCESSIBLE ELEVATOR ->", fill=(30, 64, 175), font=font_sm)
    draw.text((55, 210), "OPEN 24 HOURS", fill=(15, 23, 42), font=font_sm)
    img.save(str(samples_dir / "sample_signage.png"))

    # 5. Sample Valid PCM WAV (16kHz mono 1.5s tone for pipeline/ASR smoke tests)
    wav_path = samples_dir / "sample_tone.wav"
    sr = 16000
    duration = 1.5
    freq = 440.0
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(int(sr * duration)):
            val = int(12000 * math.sin(2.0 * math.pi * freq * (i / sr)))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))

    print(f"Generated sample files in {samples_dir}")


if __name__ == "__main__":
    generate_all_samples()
