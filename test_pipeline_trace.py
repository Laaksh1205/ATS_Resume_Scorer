import sys
import os
import traceback

def log_trace(msg):
    with open('trace.txt', 'a') as f:
        f.write(msg + '\n')
    print(msg)

log_trace('Starting script...')

try:
    log_trace('Importing spacy...')
    import spacy
    log_trace('Importing sentence_transformers...')
    from sentence_transformers import SentenceTransformer
    log_trace('Importing IssueDetail...')
    from backend.models.schemas import IssueDetail
    log_trace('Importing parse_resume...')
    from backend.services.groq_parser import parse_resume, parse_job_description
    log_trace('Importing compare_resume...')
    from backend.services.jd_matcher import compare_resume_with_jd
    log_trace('Importing analyze_issues...')
    from backend.services.feedback_engine import analyze_issues, generate_issues_summary
    log_trace('Importing calculate_overall_score...')
    from backend.services.ats_scorer import calculate_overall_score, validate_skills_with_projects
    log_trace('Importing get_role_benchmark...')
    from backend.services.benchmarks import get_role_benchmark
    log_trace('Importing analyzer...')
    from backend.services.resume_analyzer import analyze_full_resume
    
    log_trace('Importing parse_resume_file...')
    from backend.services.resume_parser import parse_resume_file

    log_trace('Loading NLP...')
    nlp = spacy.load('en_core_web_md')
    log_trace('Loading embedder...')
    embedder = SentenceTransformer('all-MiniLM-L6-v2')

    dummy_pdf = b'%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n4 0 obj\n<< /Length 53 >>\nstream\nBT\n/F1 12 Tf\n72 712 Td\n(John Doe, Software Engineer, Python, React) Tj\nET\nendstream\nendobj\n5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\nxref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n0000000223 00000 n \n0000000326 00000 n \ntrailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n414\n%%EOF'

    log_trace('Parsing PDF...')
    text, meta = parse_resume_file(dummy_pdf, 'test.pdf')
    log_trace('Extracted text successfully')

    log_trace('Analyzing...')
    result = analyze_full_resume(text, nlp, embedder, '')
    log_trace(f"Score: {result.get('ATS_score')}")

except Exception as e:
    log_trace('CRASHED WITH EXCEPTION:')
    log_trace(traceback.format_exc())

log_trace('Done!')
