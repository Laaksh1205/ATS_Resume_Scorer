"""
Unit tests for backend/services/groq_parser.py

Tests cover the pure helper functions that don't require a network call:
  - _try_parse_json: markdown fence stripping, valid JSON, invalid JSON
  - _validate_resume_result: default injection, list coercion, duration_months coercion
  - _validate_jd_result: default injection, list coercion

The LLM-calling functions (parse_resume, parse_job_description) are tested
with the Groq client mocked so no real API calls are made.
"""
import pytest
from unittest.mock import MagicMock, patch

from backend.services.groq_parser import (
    _try_parse_json,
    _validate_resume_result,
    _validate_jd_result,
)


# ── _try_parse_json ───────────────────────────────────────────────────────────

class TestTryParseJson:
    def test_plain_valid_json(self):
        result = _try_parse_json('{"name": "Alice", "skills": ["Python"]}')
        assert result == {"name": "Alice", "skills": ["Python"]}

    def test_strips_json_code_fence(self):
        text = '```json\n{"name": "Alice"}\n```'
        result = _try_parse_json(text)
        assert result == {"name": "Alice"}

    def test_strips_plain_code_fence(self):
        text = '```\n{"name": "Bob"}\n```'
        result = _try_parse_json(text)
        assert result == {"name": "Bob"}

    def test_returns_none_for_invalid_json(self):
        result = _try_parse_json("this is not json at all")
        assert result is None

    def test_returns_none_for_partial_json(self):
        result = _try_parse_json('{"name": "Alice"')  # unclosed brace
        assert result is None

    def test_returns_none_for_empty_string(self):
        result = _try_parse_json("")
        assert result is None

    def test_handles_nested_json(self):
        text = '{"experience": [{"job_title": "Engineer", "duration_months": 12}]}'
        result = _try_parse_json(text)
        assert result["experience"][0]["duration_months"] == 12

    def test_whitespace_only_is_invalid(self):
        result = _try_parse_json("   ")
        assert result is None


# ── _validate_resume_result ───────────────────────────────────────────────────

class TestValidateResumeResult:
    def test_fills_missing_string_defaults(self):
        result = _validate_resume_result({})
        assert result["name"] == ""
        assert result["professional_summary"] == ""

    def test_fills_missing_list_defaults(self):
        result = _validate_resume_result({})
        for field in ("skills", "experience", "education", "certifications", "projects",
                      "action_verbs", "keywords"):
            assert isinstance(result[field], list), f"{field} should be a list"
            assert result[field] == [], f"{field} should default to []"

    def test_fills_none_values(self):
        result = _validate_resume_result({"skills": None, "experience": None})
        assert result["skills"] == []
        assert result["experience"] == []

    def test_coerces_non_list_to_empty_list(self):
        # If LLM returns a string instead of a list
        result = _validate_resume_result({"skills": "Python, FastAPI"})
        assert result["skills"] == []

    def test_preserves_valid_values(self):
        data   = {"name": "Alice", "skills": ["Python", "Docker"], "email": "a@b.com"}
        result = _validate_resume_result(data)
        assert result["name"] == "Alice"
        assert result["skills"] == ["Python", "Docker"]
        assert result["email"] == "a@b.com"

    def test_experience_duration_months_coerced_to_int(self):
        data = {"experience": [{"duration_months": "12"}]}
        result = _validate_resume_result(data)
        assert result["experience"][0]["duration_months"] == 12

    def test_experience_duration_months_bad_value_defaults_zero(self):
        data = {"experience": [{"duration_months": "not-a-number"}]}
        result = _validate_resume_result(data)
        assert result["experience"][0]["duration_months"] == 0

    def test_experience_defaults_injected(self):
        data   = {"experience": [{}]}
        result = _validate_resume_result(data)
        exp    = result["experience"][0]
        for field in ("job_title", "company", "start_date", "end_date", "description"):
            assert field in exp

    def test_projects_defaults_injected(self):
        data   = {"projects": [{}]}
        result = _validate_resume_result(data)
        proj   = result["projects"][0]
        assert "title" in proj
        assert "description" in proj
        assert "technologies" in proj

    def test_skips_non_dict_experience_entries(self):
        # Should not crash when an experience entry is not a dict
        data   = {"experience": ["not a dict", {"job_title": "Engineer"}]}
        result = _validate_resume_result(data)
        assert result["experience"][1]["job_title"] == "Engineer"


# ── _validate_jd_result ───────────────────────────────────────────────────────

class TestValidateJdResult:
    def test_fills_missing_string_defaults(self):
        result = _validate_jd_result({})
        assert result["job_title"] == ""
        assert result["experience_required"] == ""
        assert result["education_required"] == ""

    def test_fills_missing_list_defaults(self):
        result = _validate_jd_result({})
        for field in ("required_skills", "preferred_skills", "key_responsibilities", "keywords"):
            assert isinstance(result[field], list), f"{field} should be a list"

    def test_fills_none_values(self):
        result = _validate_jd_result({"required_skills": None})
        assert result["required_skills"] == []

    def test_coerces_non_list_to_empty_list(self):
        result = _validate_jd_result({"required_skills": "Python"})
        assert result["required_skills"] == []

    def test_preserves_valid_values(self):
        data   = {"job_title": "ML Engineer", "required_skills": ["Python", "PyTorch"]}
        result = _validate_jd_result(data)
        assert result["job_title"] == "ML Engineer"
        assert result["required_skills"] == ["Python", "PyTorch"]


# ── parse_resume (with mocked Groq client) ────────────────────────────────────

class TestParseResumeMocked:
    @patch("backend.services.groq_parser._get_client")
    def test_successful_parse_returns_validated_dict(self, mock_get_client):
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client

        # Simulate Groq returning valid JSON on first call
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content='{"name": "Alice", "skills": ["Python"]}'))]
        )

        from backend.services.groq_parser import parse_resume
        result = parse_resume("Alice is a Python developer.")

        assert result["name"] == "Alice"
        assert "Python" in result["skills"]
        # Defaults filled in by _validate_resume_result
        assert isinstance(result["experience"], list)

    @patch("backend.services.groq_parser._get_client")
    def test_retries_on_invalid_json_then_succeeds(self, mock_get_client):
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client

        valid_json = '{"name": "Bob", "skills": ["Docker"]}'
        mock_client.chat.completions.create.side_effect = [
            # First call: garbage response
            MagicMock(choices=[MagicMock(message=MagicMock(content="not json"))]),
            # Second call (retry): valid JSON
            MagicMock(choices=[MagicMock(message=MagicMock(content=valid_json))]),
        ]

        from backend.services.groq_parser import parse_resume
        result = parse_resume("Bob uses Docker.")

        assert result["name"] == "Bob"
        assert mock_client.chat.completions.create.call_count == 2

    @patch("backend.services.groq_parser._get_client")
    def test_raises_on_two_consecutive_failures(self, mock_get_client):
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client

        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="still not json"))]
        )

        from backend.services.groq_parser import parse_resume
        with pytest.raises(ValueError, match="unparseable"):
            parse_resume("Some resume text.")
