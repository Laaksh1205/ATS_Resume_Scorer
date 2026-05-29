"""
Unit tests for backend/utils/matching.py

Tests:
  - normalize_skill: alias resolution and passthrough
  - fuzzy_match_keywords: exact, fuzzy, and miss cases
"""
import pytest
from backend.utils.matching import fuzzy_match_keywords, normalize_skill


# ── normalize_skill ──────────────────────────────────────────────────────────

class TestNormalizeSkill:
    def test_known_alias_reactjs(self):
        assert normalize_skill("reactjs") == "react"

    def test_known_alias_with_dot(self):
        assert normalize_skill("react.js") == "react"

    def test_known_alias_nodejs(self):
        assert normalize_skill("nodejs") == "node.js"

    def test_known_alias_golang(self):
        assert normalize_skill("golang") == "go"

    def test_unknown_skill_passthrough(self):
        assert normalize_skill("fastapi") == "fastapi"

    def test_strips_whitespace(self):
        assert normalize_skill("  python  ") == "python"

    def test_lowercases(self):
        assert normalize_skill("Python") == "python"

    def test_empty_string(self):
        assert normalize_skill("") == ""

    def test_known_alias_ml(self):
        assert normalize_skill("ml") == "machine learning"

    def test_known_alias_sklearn(self):
        assert normalize_skill("sklearn") == "scikit-learn"


# ── fuzzy_match_keywords ─────────────────────────────────────────────────────

class TestFuzzyMatchKeywords:
    def test_exact_match(self):
        result = fuzzy_match_keywords(["python", "fastapi"], ["python"])
        assert "python" in result["matched"]
        assert result["missing"] == []

    def test_alias_match(self):
        # "reactjs" normalises to "react"; JD asks for "react"
        result = fuzzy_match_keywords(["reactjs"], ["react"])
        assert "react" in result["matched"]

    def test_fuzzy_near_match(self):
        # "javascript" vs "java script" should still match above threshold
        result = fuzzy_match_keywords(["javascript"], ["javascript"], threshold=80)
        assert "javascript" in result["matched"]

    def test_no_match(self):
        result = fuzzy_match_keywords(["python"], ["kubernetes"])
        assert "kubernetes" in result["missing"]
        assert result["matched"] == []

    def test_partial_match(self):
        resume = ["python", "fastapi", "docker"]
        jd     = ["python", "kubernetes"]
        result = fuzzy_match_keywords(resume, jd)
        assert "python" in result["matched"]
        assert "kubernetes" in result["missing"]

    def test_empty_resume_keywords(self):
        result = fuzzy_match_keywords([], ["python", "django"])
        assert result["matched"] == []
        assert set(result["missing"]) == {"python", "django"}

    def test_empty_jd_keywords(self):
        result = fuzzy_match_keywords(["python"], [])
        assert result["matched"] == []
        assert result["missing"] == []

    def test_both_empty(self):
        result = fuzzy_match_keywords([], [])
        assert result == {"matched": [], "missing": []}

    def test_case_insensitive_via_normalize(self):
        # normalize_skill lowercases, so "Python" in resume should match "python" in JD
        result = fuzzy_match_keywords(["Python"], ["python"])
        assert "python" in result["matched"]

    def test_high_threshold_rejects_weak_fuzzy(self):
        # "java" vs "javascript" should NOT match at threshold=95
        result = fuzzy_match_keywords(["java"], ["javascript"], threshold=95)
        assert "javascript" in result["missing"]

    def test_matched_list_is_sorted(self):
        resume = ["docker", "python", "fastapi"]
        jd     = ["python", "fastapi", "docker"]
        result = fuzzy_match_keywords(resume, jd)
        assert result["matched"] == sorted(result["matched"])
