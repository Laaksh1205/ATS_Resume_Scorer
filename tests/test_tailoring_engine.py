import pytest
from unittest.mock import patch, MagicMock

from backend.services.tailoring_engine import generate_tailoring_suggestions

@patch('backend.services.tailoring_engine._get_client')
@patch('backend.services.tailoring_engine._call_groq')
@patch('backend.services.tailoring_engine._try_parse_json')
def test_generate_tailoring_suggestions_success(mock_try_parse, mock_call_groq, mock_get_client):
    mock_try_parse.return_value = {
        "suggestions": [
            {
                "section": "Experience",
                "original_text": "Built a website",
                "suggested_text": "Developed a scalable website using React and Node.js",
                "reasoning": "Added tech stack keywords."
            }
        ]
    }
    
    parsed_resume = {"experience": [{"description": "Built a website"}]}
    job_description = "Looking for a React developer."
    
    suggestions = generate_tailoring_suggestions(parsed_resume, job_description)
    
    assert len(suggestions) == 1
    assert suggestions[0]["suggested_text"] == "Developed a scalable website using React and Node.js"

def test_generate_tailoring_suggestions_empty_jd():
    parsed_resume = {"experience": []}
    assert generate_tailoring_suggestions(parsed_resume, "") == []
    assert generate_tailoring_suggestions(parsed_resume, None) == []

@patch('backend.services.tailoring_engine._get_client')
@patch('backend.services.tailoring_engine._call_groq')
@patch('backend.services.tailoring_engine._try_parse_json')
def test_generate_tailoring_suggestions_retry_on_invalid_json(mock_try_parse, mock_call_groq, mock_get_client):
    # First returns None, second returns valid JSON
    mock_try_parse.side_effect = [
        None, 
        {"suggestions": [{"section": "Exp", "original_text": "A", "suggested_text": "B", "reasoning": "C"}]}
    ]
    
    parsed_resume = {}
    job_description = "JD"
    
    suggestions = generate_tailoring_suggestions(parsed_resume, job_description)
    assert len(suggestions) == 1
    assert mock_try_parse.call_count == 2
