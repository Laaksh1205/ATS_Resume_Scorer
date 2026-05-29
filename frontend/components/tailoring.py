import streamlit as st
from typing import Any, Dict

def display_tailoring_suggestions(suggestions: list) -> None:
    st.markdown("### ✨ AI Resume Tailoring")
    st.info("Here are targeted rewrite suggestions to better align your resume with the job description.")
    
    if not suggestions:
        st.success("Your resume already aligns well with the job description! No critical rewrites needed.")
        return

    for i, sugg in enumerate(suggestions):
        with st.expander(f"Suggestion {i+1}: {sugg.get('section', 'Experience')}"):
            st.markdown("**Original:**")
            st.error(sugg.get('original_text', ''))
            
            st.markdown("**Suggested Rewrite:**")
            st.success(sugg.get('suggested_text', ''))
            
            st.markdown("**Why:**")
            st.markdown(f"_{sugg.get('reasoning', '')}_")
