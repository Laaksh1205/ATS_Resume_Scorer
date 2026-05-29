import re
from typing import Optional

def get_role_benchmark(job_title: Optional[str]) -> float:
    """
    Returns an estimated average ATS benchmark score based on the job title.
    If the role is unrecognized or no title is provided, returns a default industry average.
    """
    if not job_title:
        return 65.0

    title = job_title.lower()

    # Heuristic dictionary mapping role keywords to average ATS scores
    # More competitive roles usually have higher average baseline scores
    benchmarks = {
        "software engineer": 72.0,
        "developer": 70.0,
        "data scientist": 75.0,
        "data analyst": 68.0,
        "product manager": 74.0,
        "project manager": 68.0,
        "designer": 65.0,
        "ux": 67.0,
        "marketing": 63.0,
        "sales": 60.0,
        "hr": 64.0,
        "recruiter": 66.0,
        "consultant": 70.0,
        "manager": 65.0,
        "intern": 55.0,
        "junior": 60.0,
        "senior": 78.0,
        "lead": 80.0,
        "director": 82.0
    }

    # Find the most specific/highest matching keyword
    matched_score = 65.0  # Default baseline
    
    # Check for seniority modifiers first
    for kw in ["director", "lead", "senior", "junior", "intern"]:
        if re.search(r'\b' + kw + r'\b', title):
            matched_score = benchmarks[kw]
            break

    # If no seniority, check role type
    if matched_score == 65.0:
        for kw, score in benchmarks.items():
            if kw in title:
                matched_score = score
                break
                
    return matched_score
