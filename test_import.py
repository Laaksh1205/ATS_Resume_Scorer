import traceback, sys

steps = [
    ("backend.services.resume_parser", "parse_resume_file"),
    ("backend.utils.file_utils", None),
    ("magic", None),
    ("pdfplumber", None),
    ("docx", None),
    ("PyPDF2", None),
]

for mod, attr in steps:
    try:
        m = __import__(mod, fromlist=[attr] if attr else [])
        if attr:
            getattr(m, attr)
        print(f"OK: {mod}" + (f".{attr}" if attr else ""))
    except Exception as e:
        print(f"FAIL: {mod}: {e}")
        traceback.print_exc()
        sys.exit(1)

print("All imports OK")
