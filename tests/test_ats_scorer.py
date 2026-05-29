"""
Unit tests for backend/services/ats_scorer.py

Tests cover:
  - _calc_formatting_score
  - _calc_keywords_score
  - _calc_content_score
  - _calc_ats_compatibility_score
  - calculate_overall_score (aggregate + penalties/bonuses)
  - validate_skills_with_projects
  - generate_strengths / generate_critical_issues / generate_improvements
  - _generate_score_interpretation

Heavy ML objects (SentenceTransformer) are mocked so tests run without GPU
or network access.
"""
import pytest
from unittest.mock import MagicMock, patch
import numpy as np

from backend.services.ats_scorer import (
    _calc_formatting_score,
    _calc_keywords_score,
    _calc_content_score,
    _calc_ats_compatibility_score,
    calculate_overall_score,
    validate_skills_with_projects,
    generate_strengths,
    generate_critical_issues,
    generate_improvements,
    _generate_score_interpretation,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────

def _make_embedder(similarity: float = 0.9):
    """Return a mock SentenceTransformer whose encode() produces vectors with
    a known cosine similarity."""
    embedder = MagicMock()
    # Two identical unit vectors → cosine similarity = 1.0
    # Two orthogonal vectors   → cosine similarity = 0.0
    # We control via the fixture argument.
    v1 = np.array([1.0, 0.0])
    v2 = np.array([similarity, (1 - similarity ** 2) ** 0.5])
    embedder.encode.side_effect = [v1, v2, v1, v2, v1, v2, v1, v2,
                                   v1, v2, v1, v2, v1, v2, v1, v2]
    return embedder


def _full_parsed_resume():
    return {
        "experience": [
            {
                "job_title": "Backend Engineer",
                "company": "Acme Corp",
                "start_date": "2022-01",
                "end_date": "2024-01",
                "duration_months": 24,
                "description": "Developed REST APIs with FastAPI serving 10K requests/day. "
                               "Improved response time by 40%. Led a team of 3 engineers.",
            }
        ],
        "education": [{"degree": "B.Tech CS", "institution": "IIT Delhi", "year": "2022"}],
        "skills": ["Python", "FastAPI", "Docker", "PostgreSQL", "Redis"],
        "professional_summary": "Backend engineer with 2 years of experience in FastAPI and cloud systems.",
        "projects": [
            {
                "title": "API Gateway",
                "description": "Built an API gateway with FastAPI and Docker handling 50K requests/day.",
                "technologies": ["FastAPI", "Docker"],
            }
        ],
        "keywords": ["REST API", "FastAPI", "microservices", "Docker", "PostgreSQL"],
        "action_verbs": ["Developed", "Improved", "Led", "Built", "Optimised"],
        "certifications": [],
    }


def _no_penalty_grammar():
    return {
        "total_errors": 0,
        "critical_errors": [],
        "moderate_errors": [],
        "minor_errors": [],
        "grammar_score": 100,
        "penalty_applied": 0.0,
        "error_free_percentage": 100,
    }


def _no_risk_location():
    return {
        "location_found": False,
        "detected_locations": [],
        "privacy_risk": "none",
        "recommendations": [],
        "penalty_applied": 0.0,
    }


# ── _calc_formatting_score ───────────────────────────────────────────────────

class TestCalcFormattingScore:
    def test_full_resume_gets_high_score(self):
        parsed = _full_parsed_resume()
        text   = "• Developed APIs\n• Improved performance\n• Led the team\n" * 5  # 15 bullets
        score  = _calc_formatting_score(parsed, text)
        assert score >= 15.0
        assert score <= 20.0

    def test_empty_resume_scores_zero(self):
        parsed = {"experience": [], "education": [], "skills": [], "professional_summary": "", "projects": []}
        score  = _calc_formatting_score(parsed, "")
        assert score == 0.0

    def test_max_capped_at_20(self):
        parsed = _full_parsed_resume()
        # Very long bullet list
        text = ("• bullet\n" * 30)
        score = _calc_formatting_score(parsed, text)
        assert score <= 20.0

    def test_score_non_negative(self):
        parsed = {"experience": [{}], "education": [], "skills": [], "professional_summary": "", "projects": []}
        score  = _calc_formatting_score(parsed, "")
        assert score >= 0.0


# ── _calc_keywords_score ─────────────────────────────────────────────────────

class TestCalcKeywordsScore:
    def test_no_jd_high_keywords(self):
        # 20 keywords + 15 skills, no JD → should be near max (but ≤25)
        score = _calc_keywords_score(
            resume_keywords=["kw" + str(i) for i in range(20)],
            skills=["skill" + str(i) for i in range(15)],
            jd_keywords=None,
        )
        assert 18.0 <= score <= 25.0

    def test_no_keywords_scores_zero(self):
        score = _calc_keywords_score([], [], jd_keywords=None)
        assert score == 0.0

    def test_jd_match_raises_score(self):
        resume_kw = ["python", "fastapi", "docker"]
        jd_kw     = ["python", "fastapi", "docker"]
        with_jd    = _calc_keywords_score(resume_kw, [], jd_keywords=jd_kw)
        without_jd = _calc_keywords_score(resume_kw, [], jd_keywords=None)
        assert with_jd >= without_jd

    def test_jd_mismatch_keeps_score_lower(self):
        resume_kw = ["cobol", "fortran"]
        jd_kw     = ["python", "fastapi", "docker", "kubernetes", "aws"]
        score = _calc_keywords_score(resume_kw, [], jd_keywords=jd_kw)
        assert score <= 25.0

    def test_max_capped_at_25(self):
        score = _calc_keywords_score(
            resume_keywords=["kw" + str(i) for i in range(30)],
            skills=["sk" + str(i) for i in range(20)],
            jd_keywords=["kw" + str(i) for i in range(30)],
        )
        assert score <= 25.0


# ── _calc_content_score ──────────────────────────────────────────────────────

class TestCalcContentScore:
    def test_good_content(self):
        grammar = _no_penalty_grammar()
        text = (
            "Improved response time by 45%. "
            "Served 10,000 users/day. Reduced costs by $50K. "
            "Led a team of 5 engineers for 2 years."
        )
        score = _calc_content_score(text, action_verbs=["Led", "Reduced", "Improved", "Developed", "Built"], grammar_results=grammar)
        assert score >= 10.0

    def test_no_action_verbs_penalised(self):
        grammar = _no_penalty_grammar()
        score   = _calc_content_score("plain text", action_verbs=[], grammar_results=grammar)
        assert score < 15.0

    def test_grammar_penalty_reduces_content_score(self):
        bad_grammar = {**_no_penalty_grammar(), "penalty_applied": 20.0}
        score       = _calc_content_score("Built 10 features", action_verbs=["Built"], grammar_results=bad_grammar)
        assert score < _calc_content_score("Built 10 features", action_verbs=["Built"], grammar_results=_no_penalty_grammar())

    def test_max_capped_at_25(self):
        grammar = _no_penalty_grammar()
        text = " ".join([
            "Developed 100% uptime. Improved 90% score. Reduced 80% cost. $50K savings.",
            "Served 10000 users. Led 5 engineers. Built 20 features.",
        ])
        score = _calc_content_score(text, action_verbs=["Developed", "Improved", "Reduced", "Served", "Led", "Built"] * 3, grammar_results=grammar)
        assert score <= 25.0


# ── _calc_ats_compatibility_score ────────────────────────────────────────────

class TestCalcAtsCompatibilityScore:
    def test_clean_resume_scores_full(self):
        location = _no_risk_location()
        parsed   = _full_parsed_resume()
        score    = _calc_ats_compatibility_score("clean text", location, parsed)
        assert score >= 13.0

    def test_high_privacy_risk_penalised(self):
        location = {**_no_risk_location(), "privacy_risk": "high", "penalty_applied": 5.0}
        parsed   = _full_parsed_resume()
        score    = _calc_ats_compatibility_score("123 Main Street, Springfield 62701", location, parsed)
        assert score <= 11.0

    def test_special_chars_penalised(self):
        location = _no_risk_location()
        parsed   = _full_parsed_resume()
        text_with_specials = "│" * 25  # > 20 special chars
        score    = _calc_ats_compatibility_score(text_with_specials, location, parsed)
        clean    = _calc_ats_compatibility_score("clean", location, parsed)
        assert score < clean

    def test_min_clamped_at_zero(self):
        location = {**_no_risk_location(), "penalty_applied": 100.0}
        parsed   = {"experience": [], "education": [], "skills": [], "professional_summary": "", "projects": []}
        score    = _calc_ats_compatibility_score("", location, parsed)
        assert score == 0.0


# ── calculate_overall_score ──────────────────────────────────────────────────

class TestCalculateOverallScore:
    def _base_call(self, **overrides):
        defaults = dict(
            text="Developed REST APIs. Improved latency by 30%. Led 3 engineers.",
            parsed_resume=_full_parsed_resume(),
            skills=["Python", "FastAPI", "Docker"],
            keywords=["REST API", "FastAPI", "Docker"],
            action_verbs=["Developed", "Improved", "Led"],
            skill_validation_results={
                "validated_skills": [{"skill": "Python", "projects": ["API Gateway"]}],
                "unvalidated_skills": [],
                "validation_percentage": 1.0,
                "validation_score": 15.0,
            },
            grammar_results=_no_penalty_grammar(),
            location_results=_no_risk_location(),
            jd_keywords=None,
            experience_months=24,
        )
        defaults.update(overrides)
        return calculate_overall_score(**defaults)

    def test_returns_all_expected_keys(self):
        result = self._base_call()
        for key in ("overall_score", "formatting_score", "keywords_score",
                    "content_score", "skill_validation_score", "ats_compatibility_score",
                    "overall_interpretation", "penalties", "bonuses"):
            assert key in result, f"Missing key: {key}"

    def test_score_in_valid_range(self):
        result = self._base_call()
        assert 0.0 <= result["overall_score"] <= 100.0

    def test_jd_penalty_applied_for_missing_keywords(self):
        # JD has 10 keywords, resume has none → > 70% missing → −15 penalty
        result = self._base_call(
            jd_keywords=["kw" + str(i) for i in range(10)],
            keywords=[],
            skills=[],
        )
        assert "missing_jd_keywords" in result["penalties"]

    def test_excellent_skill_validation_bonus(self):
        result = self._base_call(
            skill_validation_results={
                "validated_skills": [{"skill": "Python", "projects": ["P1"]}] * 5,
                "unvalidated_skills": [],
                "validation_percentage": 1.0,
                "validation_score": 15.0,
            }
        )
        assert "excellent_skill_validation" in result["bonuses"]

    def test_perfect_grammar_bonus(self):
        result = self._base_call(grammar_results={**_no_penalty_grammar(), "total_errors": 0})
        assert "perfect_grammar" in result["bonuses"]

    def test_empty_resume_scores_low(self):
        result = self._base_call(
            text="",
            parsed_resume={"experience": [], "education": [], "skills": [],
                           "professional_summary": "", "projects": []},
            skills=[],
            keywords=[],
            action_verbs=[],
            skill_validation_results={
                "validated_skills": [], "unvalidated_skills": [],
                "validation_percentage": 0.0, "validation_score": 0.0,
            },
        )
        assert result["overall_score"] <= 30.0


# ── validate_skills_with_projects ────────────────────────────────────────────

class TestValidateSkillsWithProjects:
    def test_skill_found_in_project_by_substring(self):
        """Substring match (no embedder call needed)."""
        embedder = MagicMock()
        result   = validate_skills_with_projects(
            skills=["FastAPI"],
            projects=[{"title": "API Gateway", "description": "Built with FastAPI and Docker"}],
            experience_entries=[],
            embedder=embedder,
        )
        assert len(result["validated_skills"]) == 1
        assert result["validated_skills"][0]["skill"] == "FastAPI"

    def test_unvalidated_skill_when_no_evidence(self):
        embedder = MagicMock()
        # encode returns two very different vectors → low similarity
        embedder.encode.side_effect = [
            np.array([1.0, 0.0]),
            np.array([0.0, 1.0]),
        ] * 10
        result = validate_skills_with_projects(
            skills=["Kubernetes"],
            projects=[{"title": "Web App", "description": "React frontend only"}],
            experience_entries=[],
            embedder=embedder,
            threshold=0.6,
        )
        assert "Kubernetes" in result["unvalidated_skills"]

    def test_empty_skills_returns_zero_score(self):
        embedder = MagicMock()
        result   = validate_skills_with_projects(
            skills=[],
            projects=[],
            experience_entries=[],
            embedder=embedder,
        )
        assert result["validation_score"] == 0.0
        assert result["validated_skills"] == []

    def test_validation_percentage_calculation(self):
        embedder = MagicMock()
        result   = validate_skills_with_projects(
            skills=["Python", "Docker"],
            projects=[
                {"title": "P1", "description": "Python backend"},
                {"title": "P2", "description": "Docker deployment"},
            ],
            experience_entries=[],
            embedder=embedder,
        )
        # Both skills are substrings → both validated
        assert result["validation_percentage"] == 1.0

    def test_validation_score_max_15(self):
        embedder = MagicMock()
        result   = validate_skills_with_projects(
            skills=["Python"],
            projects=[{"title": "P", "description": "Python everything"}],
            experience_entries=[],
            embedder=embedder,
        )
        assert result["validation_score"] <= 15.0


# ── _generate_score_interpretation ───────────────────────────────────────────

class TestGenerateScoreInterpretation:
    @pytest.mark.parametrize("score,expected_fragment", [
        (95.0, "Excellent"),
        (85.0, "Great"),
        (73.0, "Good"),
        (62.0, "Fair"),
        (51.0, "Below Average"),
        (30.0, "Poor"),
    ])
    def test_interpretation_bands(self, score, expected_fragment):
        result = _generate_score_interpretation(score)
        assert expected_fragment in result


# ── generate_strengths / generate_critical_issues / generate_improvements ───

class TestGenerateHelpers:
    def _score_results(self, formatting=18, keywords=22, content=22, skill_val=13, ats_compat=14):
        return {
            "formatting_score": formatting,
            "keywords_score": keywords,
            "content_score": content,
            "skill_validation_score": skill_val,
            "ats_compatibility_score": ats_compat,
        }

    def test_generate_strengths_all_high(self):
        scores     = self._score_results()
        skill_val  = {"validation_percentage": 0.95, "validated_skills": [{"skill": "Python", "projects": ["P"]}] * 5}
        grammar    = _no_penalty_grammar()
        strengths  = generate_strengths(scores, skill_val, grammar)
        assert len(strengths) >= 3

    def test_generate_strengths_empty_when_all_low(self):
        scores    = self._score_results(formatting=5, keywords=5, content=5, skill_val=2, ats_compat=5)
        skill_val = {"validation_percentage": 0.1, "validated_skills": []}
        grammar   = {**_no_penalty_grammar(), "total_errors": 5}
        strengths = generate_strengths(scores, skill_val, grammar)
        # Falls back to the "potential" message
        assert len(strengths) >= 1
        assert any("potential" in s.lower() for s in strengths)

    def test_generate_critical_issues_detects_high_privacy(self):
        scores   = self._score_results()
        grammar  = _no_penalty_grammar()
        location = {**_no_risk_location(), "privacy_risk": "high"}
        issues   = generate_critical_issues(scores, grammar, location)
        assert any("privacy" in i.lower() for i in issues)

    def test_generate_critical_issues_empty_when_clean(self):
        scores   = self._score_results()
        grammar  = _no_penalty_grammar()
        location = _no_risk_location()
        issues   = generate_critical_issues(scores, grammar, location)
        assert issues == []

    def test_generate_improvements_mid_range_scores(self):
        scores = self._score_results(formatting=13, keywords=16, content=16, skill_val=9, ats_compat=10)
        skill_val = {"validation_percentage": 0.5, "unvalidated_skills": ["Docker", "Redis"]}
        improvements = generate_improvements(scores, skill_val)
        assert len(improvements) >= 1
