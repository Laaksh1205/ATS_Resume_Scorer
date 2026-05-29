FROM python:3.11-slim

WORKDIR /app

# Install system dependencies required for WeasyPrint if needed by frontend (though backend generates it, frontend might need some libs for Streamlit)
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install dependencies. We skip large ML deps for frontend-only if possible, but for simplicity we'll just install the same requirements or subset.
# In a real-world scenario, you might split requirements.txt into requirements-backend.txt and requirements-frontend.txt.
RUN pip install --no-cache-dir -r requirements.txt

COPY frontend ./frontend

EXPOSE 8501

CMD ["streamlit", "run", "frontend/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
