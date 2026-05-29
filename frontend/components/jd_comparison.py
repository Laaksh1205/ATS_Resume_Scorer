from typing import Any, Dict, Optional

import streamlit as st


def display_jd_comparison(jd_comparison: Optional[Dict[str, Any]]) -> None:
    if not jd_comparison:
        return  # caller decides whether to render the section at all

    st.markdown("### 🎯 Job Description Match")

    match_pct = float(jd_comparison.get("match_percentage", 0))
    semantic = float(jd_comparison.get("semantic_similarity", 0))
    matched = jd_comparison.get("matched_keywords", []) or []
    missing = jd_comparison.get("missing_keywords", []) or []
    gap = jd_comparison.get("skills_gap", []) or []

    top_l, top_r = st.columns(2)
    with top_l:
        st.metric("Match Percentage", f"{match_pct:.0f}%")
        st.progress(min(max(match_pct / 100.0, 0.0), 1.0))
    with top_r:
        st.metric("Semantic Similarity", f"{semantic * 100:.0f}%")
        st.progress(min(max(semantic, 0.0), 1.0))

    st.markdown("#### Side-by-Side Analysis")
    
    # JD Side vs Resume Side
    left, right = st.columns(2)
    with left:
        st.markdown("""
        <div style="background-color:#f8f9fa; padding:15px; border-radius:10px; height:100%;">
            <h4 style="color:#333; margin-top:0;">📝 Resume Contains</h4>
            <p style="color:#28a745; font-weight:bold;">✅ Matched Keywords</p>
        """, unsafe_allow_html=True)
        if matched:
            for kw in matched[:15]:
                st.markdown(f"- {kw}")
        else:
            st.markdown("_None matched yet_")
        st.markdown("</div>", unsafe_allow_html=True)
        
    with right:
        st.markdown("""
        <div style="background-color:#fff5f5; padding:15px; border-radius:10px; height:100%;">
            <h4 style="color:#333; margin-top:0;">📋 Job Description Needs</h4>
            <p style="color:#dc3545; font-weight:bold;">❌ Missing Keywords / Skills Gap</p>
        """, unsafe_allow_html=True)
        all_missing = list(set(missing + gap))
        if all_missing:
            for kw in all_missing[:15]:
                st.markdown(f"- {kw}")
        else:
            st.markdown("_No missing keywords or skills gap detected!_")
        st.markdown("</div>", unsafe_allow_html=True)
