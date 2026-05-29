import pandas as pd
import requests
import streamlit as st
from typing import List, Dict, Any

from frontend.services import api_client
from frontend.views.scorer import _read_jd, _show_backend_error

def render() -> None:
    st.title("📂 Batch Analysis")
    st.markdown("Upload multiple resumes to analyze and rank them against a single job description.")

    access_token = st.session_state.get("access_token")
    if not access_token:
        st.warning("⚠️ Sign in from the sidebar to use batch analysis.")
        return

    st.markdown("---")
    
    st.markdown("### 1. Job Description")
    jd_method = st.radio(
        "Input method:",
        ["Paste Text", "Upload .txt File"],
        horizontal=True,
        key="batch_jd_input_method",
    )
    
    jd_file = None
    jd_text = ""
    
    if jd_method == "Upload .txt File":
        jd_file = st.file_uploader("Choose JD file (.txt only)", type=["txt"], key="batch_jd_upload")
    else:
        jd_text = st.text_area("Paste job description text:", height=150, key="batch_jd_text")
        
    job_description = _read_jd(jd_file, jd_text)
    
    st.markdown("### 2. Resumes")
    resume_files = st.file_uploader(
        "Choose multiple resume files",
        type=["pdf", "doc", "docx"],
        accept_multiple_files=True,
        key="batch_resume_upload",
    )
    
    if not resume_files:
        st.info("👆 Upload at least one resume to begin.")
        return
        
    st.markdown(f"**{len(resume_files)} resumes ready for analysis.**")
    
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        analyze_batch = st.button("🚀 Analyze Batch", use_container_width=True, type="primary")

    if not analyze_batch and "batch_results" not in st.session_state:
        return
        
    if analyze_batch:
        try:
            with st.spinner(f"Analyzing {len(resume_files)} resumes... this may take a few minutes."):
                response = api_client.analyze_batch(
                    resume_files=resume_files,
                    job_description=job_description,
                    access_token=access_token,
                )
            st.session_state["batch_results"] = response.get("results", [])
            st.success("✅ Batch analysis complete!")
        except requests.RequestException as exc:
            _show_backend_error(exc)
            return

    results = st.session_state.get("batch_results", [])
    if results:
        _display_batch_results(results, bool(job_description))

def _display_batch_results(results: List[Dict[str, Any]], has_jd: bool) -> None:
    st.markdown("---")
    st.markdown("### 📊 Batch Rankings")
    
    # Convert to DataFrame
    df_data = []
    for r in results:
        if r.get("error"):
            df_data.append({
                "Candidate": r.get("candidate_name", r.get("filename")),
                "Filename": r.get("filename"),
                "ATS Score": 0.0,
                "Match %": 0.0,
                "Matched Keywords": "",
                "Missing Keywords": "",
                "Status": "Error: " + r.get("error", "Unknown")
            })
        else:
            df_data.append({
                "Candidate": r.get("candidate_name", r.get("filename")),
                "Filename": r.get("filename"),
                "ATS Score": r.get("ats_score", 0.0),
                "Match %": r.get("match_percentage", 0.0),
                "Matched Keywords": ", ".join(r.get("matched_keywords", [])[:5]),
                "Missing Keywords": ", ".join(r.get("missing_keywords", [])[:5]),
                "Status": "Success"
            })
            
    df = pd.DataFrame(df_data)
    
    # Sort
    if has_jd:
        df = df.sort_values(by=["Match %", "ATS Score"], ascending=[False, False])
    else:
        df = df.sort_values(by=["ATS Score"], ascending=[False])
        
    df = df.reset_index(drop=True)
    df.index = df.index + 1  # 1-indexed ranks
    
    # Configure columns to show
    cols_to_show = ["Candidate", "Filename", "ATS Score"]
    if has_jd:
        cols_to_show.extend(["Match %", "Matched Keywords", "Missing Keywords"])
    cols_to_show.append("Status")
    
    st.dataframe(
        df[cols_to_show],
        use_container_width=True,
        height=400
    )
    
    # Export CSV
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Rankings as CSV",
        data=csv,
        file_name="ats_batch_rankings.csv",
        mime="text/csv",
    )
