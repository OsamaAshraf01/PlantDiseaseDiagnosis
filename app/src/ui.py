"""Demo web UI loader (markup lives in templates/index.html)."""

from pathlib import Path

INDEX_PAGE = (Path(__file__).resolve().parent / "templates" / "index.html").read_text(encoding="utf-8")
