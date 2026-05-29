"""
Unit tests for backend/services/feedback_engine.py

Tests:
  - analyze_issues: verifies the correct IssueDetail objects are generated
    (or not generated) for each of the 10 checks.
  - generate_issues_summary: verifies it returns issue titles correctly.
"""
import pytest
from backend.services.feedback_engine import analyze_issues, generate_issues_summary
from backend.models.schemas import IssueDetail


# ── Helpers ───────────────────────────────────────────────────────────────────

def _full_parsed_resume():
    return {
        "experience": [
            {
                "job_title": "Backend Engineer",
                "company": "Acme",
                "start_date": "2022-01",
                "end_date": "2024-01",
                "duration_months": 24,
                "description": "Developed REST APIs. Improved latency by 40%. Led 3 engineers.",
            }
        ],
        "education": [{"degree": "B.Tech CS", "institution": "IIT Delhi", "year": "2022"}],
        "skills": ["Python", "FastAPI", "Docker", "PostgreSQL", "Redis"],
        "professional_summary": "Backend engineer with 2 years of FastAPI experience.",
        "projects": [
            {
                "title": "API Gateway",
                "description": "Built with FastAPI and Docker handling 50K req/day.",
                "technologies": ["FastAPI", "Docker"],
            }
        ],
    }


def _full_scores():
    return {
        "formatting_score": 18.0,
        "keywords_score": 22.0,
        "content_score": 22.0,
        "skill_validation_score": 13.0,
        "ats_compatibility_score": 14.0,
    }


def _full_skill_validation():
    return {
        "validated_skills": [
            {"skill": "Python",  "projects": ["API Gateway"]},
            {"skill": "FastAPI", "projects": ["API Gateway"]},
            {"skill": "Docker",  "projects": ["API Gateway"]},
        ],
        "unvalidated_skills": [],
        "validation_percentage": 1.0,
    }


def _call_analyze(parsed_resume=None, resume_text=None, skills=None,
                  projects=None, action_verbs=None, skill_validation=None,
                  scores=None, contact_info=None):
    """Shortcut that fills sensible defaults for any omitted argument."""
    pr = parsed_resume or _full_parsed_resume()
    return analyze_issues(
        resume_text    = resume_text or "Developed REST APIs. Improved 40%. Led engineers.",
        parsed_resume  = pr,
        skills         = skills if skills is not None else pr.get("skills", []),
        projects       = projects if projects is not None else pr.get("projects", []),
        action_verbs   = action_verbs if action_verbs is not None else ["Developed", "Improved", "Led"],
        skill_validation = skill_validation or _full_skill_validation(),
        scores         = scores or _full_scores(),
        contact_info   = contact_info or {"email": "a@b.com", "phone": "1234", "linkedin": "li.com/in/x"},
    )


def _issue_titles(issues):
    return [i.issue_title for i in issues]


# ── No issues on a perfect resume ────────────────────────────────────────────

class TestAnalyzeIssuesCleanResume:
    def test_no_issues_for_complete_resume(self):
        issues = _call_analyze()
        assert issues == [], f"Expected no issues, got: {_issue_titles(issues)}"

    def test_all_items_are_issue_detail_instances(self):
        # Even if issues are raised, they must be IssueDetail instances
        issues = analyze_issues(
            resume_text   = "",
            parsed_resume = {"experience": [], "education": [], "skills": [],
                             "professional_summary": "", "projects": []},
            skills=[], projects=[], action_verbs=[],
            skill_validation={"validated_skills": [], "unvalidated_skills": [],
                               "validation_percentage": 0.0},
            scores={"formatting_score": 5, "keywords_score": 5,
                    "content_score": 5, "skill_validation_score": 2,
                    "ats_compatibility_score": 5},
            contact_info=None,
        )
        for issue in issues:
            assert isinstance(issue, IssueDetail)


# ── Missing Projects ──────────────────────────────────────────────────────────

class TestMissingProjects:
    def test_flags_missing_projects(self):
        parsed = {**_full_parsed_resume(), "projects": []}
        # Resume text must NOT contain any of the project-signal keywords
        # ('project', 'github.com', 'deployed', 'built a', etc.)
        issues = _call_analyze(parsed_resume=parsed, projects=[],
                               resume_text="Just a plain list of skills and contact details only.")
        assert "Missing Projects Section" in _issue_titles(issues)

    def test_no_flag_when_projects_present(self):
        issues = _call_analyze()
        assert "Missing Projects Section" not in _issue_titles(issues)

    def test_no_flag_when_github_in_text(self):
        parsed = {**_full_parsed_resume(), "projects": []}
        issues = _call_analyze(parsed_resume=parsed, projects=[],
                               resume_text="See my work at github.com/user/repo")
        assert "Missing Projects Section" not in _issue_titles(issues)


# ── Missing Experience ────────────────────────────────────────────────────────

class TestMissingExperience:
    def test_flags_missing_experience(self):
        parsed = {**_full_parsed_resume(), "experience": []}
        issues = _call_analyze(parsed_resume=parsed,
                               resume_text="Education section only, no work history at all")
        assert "Missing Work Experience Section" in _issue_titles(issues)

    def test_no_flag_when_experience_present(self):
        issues = _call_analyze()
        assert "Missing Work Experience Section" not in _issue_titles(issues)

    def test_no_flag_when_intern_keyword_in_text(self):
        parsed = {**_full_parsed_resume(), "experience": []}
        issues = _call_analyze(parsed_resume=parsed,
                               resume_text="Completed an internship at a startup")
        assert "Missing Work Experience Section" not in _issue_titles(issues)


# ── Missing Education ─────────────────────────────────────────────────────────

class TestMissingEducation:
    def test_flags_missing_education(self):
        parsed = {**_full_parsed_resume(), "education": []}
        # Resume text must NOT contain any of the education-signal keywords
        # ('bachelor', 'university', 'b.tech', 'cgpa', 'gpa', 'graduated', etc.)
        issues = _call_analyze(parsed_resume=parsed,
                               resume_text="Only previous employment history is listed here.")
        assert "Missing Education Section" in _issue_titles(issues)

    def test_no_flag_when_education_present(self):
        issues = _call_analyze()
        assert "Missing Education Section" not in _issue_titles(issues)

    def test_no_flag_when_bachelor_in_text(self):
        parsed = {**_full_parsed_resume(), "education": []}
        issues = _call_analyze(parsed_resume=parsed,
                               resume_text="Bachelor of Science in Computer Science")
        assert "Missing Education Section" not in _issue_titles(issues)


# ── Missing/Weak Skills ───────────────────────────────────────────────────────

class TestMissingSkills:
    def test_flags_weak_skills(self):
        parsed = {**_full_parsed_resume(), "skills": []}
        issues = _call_analyze(parsed_resume=parsed, skills=[])
        assert "Missing or Weak Skills Section" in _issue_titles(issues)

    def test_no_flag_when_skills_sufficient(self):
        issues = _call_analyze()
        assert "Missing or Weak Skills Section" not in _issue_titles(issues)


# ── Unvalidated Skills ────────────────────────────────────────────────────────

class TestUnvalidatedSkills:
    def test_flags_mostly_unvalidated(self):
        skill_val = {
            "validated_skills":   [{"skill": "Python", "projects": ["P1"]}],
            "unvalidated_skills": ["Docker", "Redis", "Kubernetes"],
            "validation_percentage": 0.25,
        }
        issues = _call_analyze(skill_validation=skill_val)
        assert "Most Skills Lack Supporting Evidence" in _issue_titles(issues)

    def test_no_flag_when_mostly_validated(self):
        issues = _call_analyze()  # default: 100% validated
        assert "Most Skills Lack Supporting Evidence" not in _issue_titles(issues)


# ── Weak Action Verbs ─────────────────────────────────────────────────────────

class TestWeakActionVerbs:
    def test_flags_missing_action_verbs(self):
        # The check only fires when len(description_lines) > 3, so we need
        # at least 4 newline-separated bullet lines in the experience description.
        parsed = {**_full_parsed_resume(), "experience": [
            {
                "job_title": "Developer", "company": "Corp",
                "start_date": "2022-01", "end_date": "2024-01",
                "duration_months": 24,
                "description": (
                    "Responsible for various backend tasks\n"
                    "Worked on the payment system\n"
                    "Helped with database schema design\n"
                    "Assisted in the deployment process"
                ),
            }
        ]}
        issues = _call_analyze(parsed_resume=parsed, action_verbs=[])
        assert "Bullet Points Lack Strong Action Verbs" in _issue_titles(issues)

    def test_no_flag_when_enough_action_verbs(self):
        issues = _call_analyze(action_verbs=["Developed", "Improved", "Led", "Built"])
        assert "Bullet Points Lack Strong Action Verbs" not in _issue_titles(issues)


# ── No Quantifiable Achievements ─────────────────────────────────────────────

class TestNoQuantifiableAchievements:
    def test_flags_when_no_numbers(self):
        parsed = {**_full_parsed_resume(), "experience": [
            {"job_title": "Dev", "company": "A", "start_date": "", "end_date": "",
             "duration_months": 12, "description": "Worked on various backend tasks and features."}
        ]}
        issues = _call_analyze(parsed_resume=parsed)
        assert "No Quantifiable Achievements Found" in _issue_titles(issues)

    def test_no_flag_when_numbers_present(self):
        issues = _call_analyze()  # default description contains "40%"
        assert "No Quantifiable Achievements Found" not in _issue_titles(issues)


# ── Missing Contact Info ──────────────────────────────────────────────────────

class TestMissingContactInfo:
    def test_flags_when_multiple_contacts_missing(self):
        issues = _call_analyze(contact_info={"email": None, "phone": None, "linkedin": None})
        assert "Incomplete Contact Information" in _issue_titles(issues)

    def test_no_flag_when_only_one_missing(self):
        # Only linkedin missing — threshold is 2+ missing
        issues = _call_analyze(contact_info={"email": "a@b.com", "phone": "1234", "linkedin": None})
        assert "Incomplete Contact Information" not in _issue_titles(issues)

    def test_no_flag_when_all_present(self):
        issues = _call_analyze()
        assert "Incomplete Contact Information" not in _issue_titles(issues)


# ── Poor Formatting ───────────────────────────────────────────────────────────

class TestPoorFormatting:
    def test_flags_low_formatting_score(self):
        scores = {**_full_scores(), "formatting_score": 5.0}
        issues = _call_analyze(scores=scores)
        assert "Poor Resume Formatting" in _issue_titles(issues)

    def test_no_flag_for_good_formatting(self):
        issues = _call_analyze()
        assert "Poor Resume Formatting" not in _issue_titles(issues)


# ── Missing Professional Summary ─────────────────────────────────────────────

class TestMissingSummary:
    def test_flags_missing_summary(self):
        parsed = {**_full_parsed_resume(), "professional_summary": ""}
        issues = _call_analyze(parsed_resume=parsed)
        assert "Missing Professional Summary" in _issue_titles(issues)

    def test_no_flag_when_summary_present(self):
        issues = _call_analyze()
        assert "Missing Professional Summary" not in _issue_titles(issues)


# ── generate_issues_summary ───────────────────────────────────────────────────

class TestGenerateIssuesSummary:
    def test_returns_issue_titles(self):
        issues = [
            IssueDetail(
                issue_title="Test Issue",
                severity_level="High",
                ats_impact="High",
                explanation="Explanation",
                where_it_appears="Somewhere",
                how_to_fix="Fix it",
                action_items=["Do X"],
                example_improvement="Example",
            )
        ]
        summary = generate_issues_summary(issues)
        assert summary == ["Test Issue"]

    def test_empty_issues_returns_empty_list(self):
        assert generate_issues_summary([]) == []

    def test_multiple_issues(self):
        def _make(title):
            return IssueDetail(
                issue_title=title, severity_level="Low", ats_impact="Low",
                explanation="", where_it_appears="", how_to_fix="",
                action_items=[], example_improvement="",
            )
        issues  = [_make("A"), _make("B"), _make("C")]
        summary = generate_issues_summary(issues)
        assert summary == ["A", "B", "C"]
