import json
import logging
from typing import Dict, List

from backend.services.groq_parser import _get_client, _call_groq, _try_parse_json

logger = logging.getLogger("ats_resume_scorer")

TAILORING_SYSTEM_PROMPT = """You are an expert technical recruiter and resume writer.
Your goal is to suggest specific improvements to a candidate's resume to better match a target job description.

Analyze the provided resume and the job description.
Provide exactly 3 to 5 highly specific rewrite suggestions for the resume's Professional Summary or Experience bullet points.

Your output MUST be a valid JSON object matching this schema exactly:
{
  "suggestions": [
    {
      "section": "Experience OR Professional Summary",
      "original_text": "The exact original bullet point or sentence from the resume",
      "suggested_text": "Your rewritten version incorporating JD keywords, action verbs, and better impact metrics",
      "reasoning": "Brief explanation of why this change improves the ATS match (e.g., 'Added keyword X, improved action verb')"
    }
  ]
}

DO NOT include markdown fences, explanations, or any other text outside the JSON object.
"""

TAILORING_USER_PROMPT = """Target Job Description:
{job_description}

Candidate's Parsed Resume:
{parsed_resume}
"""

def generate_tailoring_suggestions(parsed_resume: Dict, job_description: str) -> List[Dict]:
    """
    Calls the LLM to suggest resume rewrites tailored to a specific job description.
    """
    if not job_description or not job_description.strip():
        return []

    client = _get_client()
    resume_subset = {
        "professional_summary": parsed_resume.get("professional_summary", ""),
        "experience": parsed_resume.get("experience", []),
        "skills": parsed_resume.get("skills", [])
    }
    
    prompt = TAILORING_USER_PROMPT.format(
        job_description=job_description[:5000],
        parsed_resume=json.dumps(resume_subset, indent=2)
    )

    try:
        raw_response = _call_groq(client, TAILORING_SYSTEM_PROMPT, prompt)
        result = _try_parse_json(raw_response)

        if result is None or "suggestions" not in result:
            logger.warning("Tailoring: LLM returned invalid JSON. Retrying...")
            strict_prompt = "Your previous response was not valid JSON. Return ONLY the raw JSON object.\n\n" + prompt
            raw_response = _call_groq(client, TAILORING_SYSTEM_PROMPT, strict_prompt)
            result = _try_parse_json(raw_response)

        if result and "suggestions" in result:
            return result["suggestions"]
        else:
            logger.error("Tailoring: Failed to parse suggestions from LLM response.")
            return []
    except Exception as e:
        logger.error(f"Tailoring engine error: {e}")
        return []
