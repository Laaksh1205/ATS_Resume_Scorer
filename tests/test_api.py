"""
Integration tests for the FastAPI API endpoints.

All external dependencies are mocked so tests run without:
  - A real Groq API key
  - A live Supabase instance
  - spaCy / SentenceTransformer models loaded from disk

Endpoints tested:
  GET  /                         → root info dict
  GET  /api/v1/health            → healthy status
  POST /api/v1/analyze-resume    → full analysis response shape
  GET  /api/v1/history           → list of history entries
  DELETE /api/v1/history/{id}    → deletion success and 404
  POST /api/v1/generate-pdf      → PDF bytes response
"""
import io
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from httpx import AsyncClient, ASGITransport

from backend.main import app
from backend.api.auth import get_current_user


# ── Shared fixtures ──────────────────────────────────────────────────────────

FAKE_USER_ID = "test-user-uuid-1234"

# Minimal AnalysisResponse payload that satisfies the Pydantic schema
MINIMAL_ANALYSIS_RESULT = {
    "ATS_score": 72.5,
    "ats_score": 72.5,
    "component_scores": {
        "formatting": 15.0,
        "keywords": 18.0,
        "content": 19.0,
        "skill_validation": 10.0,
        "ats_compatibility": 12.0,
    },
    "issues_summary": ["Missing Projects Section"],
    "detailed_feedback": [
        {
            "issue_title":        "Missing Projects Section",
            "severity_level":     "High",
            "ats_impact":         "High",
            "explanation":        "No projects section found.",
            "where_it_appears":   "Structure",
            "how_to_fix":         "Add projects.",
            "action_items":       ["Add a Projects section"],
            "example_improvement": "PROJECTS\\n• Built XYZ...",
        }
    ],
    "jd_match_analysis": None,
    "skill_validation_details": {
        "validated": [],
        "unvalidated": ["Python"],
        "total": 1,
        "validated_count": 0,
        "validation_pct": 0.0,
    },
    "keyword_match": 0.0,
    "missing_keywords": [],
    "matched_keywords": [],
    "skills": ["Python"],
    "jd_comparison": None,
    "warnings": [],
    "interpretation": "Fair. Significant improvements needed.",
    "strengths": [],
    "critical_issues": [],
    "suggestions": [],
}


@pytest.fixture
def override_auth():
    """Override JWT auth so tests don't need a real Supabase token."""
    app.dependency_overrides[get_current_user] = lambda: FAKE_USER_ID
    yield
    app.dependency_overrides.clear()


@pytest.fixture
def mock_app_state():
    """Attach minimal mock NLP objects to app.state so routes don't crash."""
    app.state.nlp      = MagicMock()
    app.state.embedder = MagicMock()
    yield
    del app.state.nlp
    del app.state.embedder


# ── Root endpoint ────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_root_returns_api_info():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert "name" in body
    assert "endpoints" in body


# ── /tailor-resume ──────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_tailor_resume_returns_suggestions(override_auth, mock_app_state):
    # Patch the engine directly at source so we don't need real PDF/LLM
    with patch("backend.services.tailoring_engine.generate_tailoring_suggestions") as mock_tailor:
        mock_tailor.return_value = [{"section": "Summary", "original_text": "A", "suggested_text": "B", "reasoning": "C"}]
        
        # We also need to patch parse_resume_file and parse_resume to prevent actual processing
        with patch("backend.services.resume_parser.parse_resume_file") as mock_parse_file, \
             patch("backend.services.groq_parser.parse_resume") as mock_parse:
            
            mock_parse_file.return_value = ("fake text", {})
            mock_parse.return_value = {}
            
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post(
                    "/api/v1/tailor-resume",
                    files={"resume": ("fake.pdf", b"fake pdf content", "application/pdf")},
                    data={"job_description": "Fake JD"},
                )
                
            assert response.status_code == 200
            body = response.json()
            assert "suggestions" in body
            assert len(body["suggestions"]) == 1
            assert body["suggestions"][0]["suggested_text"] == "B"

# ── /analyze-batch ────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_analyze_batch_returns_list(override_auth, mock_app_state):
    # Patch resume parsing and full analysis
    with patch("backend.services.resume_parser.parse_resume_file") as mock_parse_file, \
         patch("backend.services.resume_analyzer.analyze_full_resume") as mock_analyze:
         
        mock_parse_file.return_value = ("John Doe\nSoftware Engineer", {})
        mock_analyze.return_value = {
            "ats_score": 85.0,
            "jd_match_analysis": {
                "match_percentage": 70.0,
                "matched_keywords": ["Python"],
                "missing_keywords": ["Docker"]
            }
        }
        
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/api/v1/analyze-batch",
                files=[
                    ("resumes", ("resume1.pdf", b"content1", "application/pdf")),
                    ("resumes", ("resume2.pdf", b"content2", "application/pdf"))
                ],
                data={"job_description": "Fake JD"},
            )
            
        assert response.status_code == 200
        body = response.json()
        assert "results" in body
        assert len(body["results"]) == 2
        assert body["results"][0]["ats_score"] == 85.0
        assert body["results"][0]["candidate_name"] == "John Doe"


# ── Health check ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_health_check_with_models_loaded(mock_app_state):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["nlp_loaded"] is True
    assert body["embedder_loaded"] is True


# ── /analyze-resume ───────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_analyze_resume_returns_valid_response(override_auth, mock_app_state):
    """End-to-end: POST a fake PDF → check that the response matches AnalysisResponse schema."""
    # routes.py lazily imports these inside the function, so we patch at the source modules.
    fake_full_result = {
        "ATS_score": 72.5, "ats_score": 72.5,
        "component_scores": {
            "formatting": 15.0, "keywords": 18.0, "content": 19.0,
            "skill_validation": 10.0, "ats_compatibility": 12.0,
        },
        "issues_summary": ["Missing Projects Section"],
        "detailed_feedback": [{
            "issue_title": "Missing Projects Section",
            "severity_level": "High", "ats_impact": "High",
            "explanation": "No projects.", "where_it_appears": "Structure",
            "how_to_fix": "Add projects.",
            "action_items": ["Add a Projects section"],
            "example_improvement": "PROJECTS\n• ...",
        }],
        "jd_comparison": None, "jd_match_analysis": None,
        "skill_validation_details": {
            "validated": [], "unvalidated": ["Python"],
            "total": 1, "validated_count": 0, "validation_pct": 0.0,
        },
        "skills": ["Python"], "matched_keywords": [], "missing_keywords": [],
        "strengths": [], "interpretation": "Fair.",
    }
    with (
        patch("backend.services.resume_parser.parse_resume_file",
              return_value=("Alice is a Python developer.", {})),
        patch("backend.services.resume_analyzer.analyze_full_resume",
              return_value=fake_full_result),
        patch("backend.database.supabase_db.save_analysis",
              new_callable=AsyncMock, return_value="fake-id"),
    ):
        fake_pdf = io.BytesIO(b"%PDF-fake-content")
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/api/v1/analyze-resume",
                files={"resume": ("test_resume.pdf", fake_pdf, "application/pdf")},
                data={"job_description": ""},
            )

    assert response.status_code == 200
    body = response.json()
    assert "ATS_score" in body
    assert "component_scores" in body
    assert isinstance(body["component_scores"]["formatting"], float)
    assert 0.0 <= body["ATS_score"] <= 100.0


@pytest.mark.asyncio
async def test_analyze_resume_missing_file_returns_422(override_auth, mock_app_state):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/analyze-resume",
            data={"job_description": "Some JD"},
            # No `resume` file part
        )
    assert response.status_code == 422  # Unprocessable Entity


@pytest.mark.asyncio
async def test_analyze_resume_unauthenticated_returns_401():
    """Without the auth override, the real auth middleware should reject the request."""
    fake_pdf = io.BytesIO(b"%PDF-fake")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/analyze-resume",
            files={"resume": ("r.pdf", fake_pdf, "application/pdf")},
        )
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_analyze_resume_parser_failure_returns_422(override_auth, mock_app_state):
    # Patch at the source module — routes.py imports parse_resume_file lazily inside the handler
    with patch("backend.services.resume_parser.parse_resume_file", side_effect=Exception("corrupt file")):
        fake_pdf = io.BytesIO(b"not a pdf")
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/api/v1/analyze-resume",
                files={"resume": ("bad.pdf", fake_pdf, "application/pdf")},
                data={"job_description": ""},
            )
    assert response.status_code == 422


# ── /history ──────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_get_history_returns_list(override_auth):
    fake_history = [
        {"id": "abc", "filename": "resume.pdf", "resume_name": "resume.pdf",
         "job_title": "Engineer", "ats_score": 72.0, "keyword_match": 0.5,
         "missing_keywords": [], "date": "2024-01-01", "created_at": "2024-01-01",
         "analysis_result": {}},
    ]
    # routes.py does: from backend.database.supabase_db import get_user_history (lazily)
    with patch("backend.database.supabase_db.get_user_history",
               new_callable=AsyncMock, return_value=fake_history):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/api/v1/history")

    assert response.status_code == 200
    body = response.json()
    assert isinstance(body, list)
    assert body[0]["id"] == "abc"
    assert body[0]["ats_score"] == 72.0


@pytest.mark.asyncio
async def test_get_history_unauthenticated_returns_401():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1/history")
    assert response.status_code == 401


# ── DELETE /history/{id} ──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_delete_history_entry_success(override_auth):
    # routes.py imports delete_analysis lazily: from backend.database.supabase_db import delete_analysis
    with patch("backend.database.supabase_db.delete_analysis",
               new_callable=AsyncMock, return_value=True):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.delete("/api/v1/history/abc-123")

    assert response.status_code == 200
    assert response.json()["status"] == "deleted"
    assert response.json()["id"] == "abc-123"


@pytest.mark.asyncio
async def test_delete_history_entry_not_found(override_auth):
    with patch("backend.database.supabase_db.delete_analysis",
               new_callable=AsyncMock, return_value=False):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.delete("/api/v1/history/nonexistent-id")

    assert response.status_code == 404


# ── POST /generate-pdf ────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_generate_pdf_returns_pdf_bytes(override_auth):
    fake_pdf_bytes = b"%PDF-1.4 fake pdf content"
    # routes.py imports these lazily inside the handler
    with (
        patch("backend.services.report_generator.generate_html_reports",
              return_value=["<html>Report</html>"]),
        patch("backend.services.pdf_export.generate_combined_pdf",
              return_value=fake_pdf_bytes),
    ):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/api/v1/generate-pdf",
                content=json.dumps(MINIMAL_ANALYSIS_RESULT),
                headers={"Content-Type": "application/json"},
            )

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content == fake_pdf_bytes
