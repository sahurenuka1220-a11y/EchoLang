"""Create a clean ZIP-ready distribution package of EchoLang 2.0."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EXCLUDE_DIRS = {
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".git",
    "dist",
    "storage",
}
EXCLUDE_EXTS = {".pyc", ".pyo", ".db", ".log"}


def build_zip() -> Path:
    dist_dir = ROOT / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    out_zip = dist_dir / "EchoLang_2.0.zip"

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for dirpath, dirnames, filenames in os.walk(ROOT):
            dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDE_DIRS)
            for fname in sorted(filenames):
                path = Path(dirpath) / fname
                if path.suffix.lower() in EXCLUDE_EXTS:
                    continue
                rel = path.relative_to(ROOT)
                zf.write(path, arcname=str(Path("EchoLang") / rel))

    print(f"Created clean distribution archive: {out_zip} ({out_zip.stat().st_size / 1024:.1f} KB)")
    return out_zip


if __name__ == "__main__":
    build_zip()
