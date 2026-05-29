"""
conftest.py — shared pytest fixtures and session-level setup.

The project has heavyweight ML dependencies (spaCy, SentenceTransformers,
Groq, WeasyPrint, pdfplumber) that are not always installed in the test
runner's environment.  We stub them out at the sys.modules level *before*
any test module is imported so that:

  1. Unit tests for pure-Python logic (scoring, matching, feedback) run
     without downloading any ML models.
  2. Integration tests (test_api.py) mock all I/O at the service layer,
     so they also don't need the real libraries at runtime.

If you want to run the full integration suite against real models, install
requirements.txt first:
    pip install -r requirements.txt
    python -m spacy download en_core_web_md
"""
import sys
from unittest.mock import MagicMock


def _stub(name: str) -> MagicMock:
    """Create a MagicMock stub and register it (and common sub-attributes)."""
    mock = MagicMock(name=name)
    mock.__spec__ = None
    sys.modules[name] = mock
    return mock


# Only stub a module if it is not already importable (i.e. not installed).
def _maybe_stub(name: str) -> None:
    try:
        __import__(name)
    except ModuleNotFoundError:
        _stub(name)


# Tests will use real modules since they are installed.

# ── External API clients ─────────────────────────────────────────────────────
_maybe_stub("groq")
if isinstance(sys.modules.get("groq"), MagicMock):
    sys.modules["groq"].Groq = MagicMock

# ── File-parsing libraries ───────────────────────────────────────────────────
_maybe_stub("pdfplumber")
_maybe_stub("PyPDF2")
_maybe_stub("docx")               # python-docx imports as `docx`
_maybe_stub("magic")              # python-magic

# ── PDF export ───────────────────────────────────────────────────────────────
_maybe_stub("weasyprint")
