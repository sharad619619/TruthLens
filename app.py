import os

import streamlit as st
from dotenv import load_dotenv

from truthlens_ai import TruthLensAnalyzer

load_dotenv()
# Prefer Streamlit Cloud secrets when deployed.
if not os.getenv("GEMINI_API_KEY"):
    secret_key = st.secrets.get("GEMINI_API_KEY", "")
    if secret_key:
        os.environ["GEMINI_API_KEY"] = secret_key

st.set_page_config(page_title="TruthLens AI", page_icon="🔍", layout="centered")

st.title("TruthLens AI")
st.caption(
    "Analyze unstructured text (news, social posts, messages) for credibility in real time."
)

with st.expander("How it works", expanded=False):
    st.write(
        "This prototype uses Gemini to extract the core claim, classify content as Real, "
        "Fake, or Misleading, then provide confidence and explanation."
    )

source_url = st.text_input(
    "Optional source URL",
    placeholder="https://example.com/article",
)

input_text = st.text_area(
    "Paste text to analyze",
    height=220,
    placeholder="Example: Breaking news headlines, forwarded messages, social media posts...",
)

analyze_clicked = st.button("Analyze Credibility", type="primary")

if analyze_clicked:
    trimmed_text = input_text.strip()
    if not trimmed_text:
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Running TruthLens analysis..."):
            try:
                analyzer = TruthLensAnalyzer()
                result = analyzer.analyze_text(trimmed_text, source_url=source_url.strip())
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
            else:
                verdict_color = {
                    "Real": "✅",
                    "Fake": "❌",
                    "Misleading": "⚠️",
                }.get(result.verdict, "⚠️")

                st.subheader("Result")
                st.markdown(f"### {verdict_color} Verdict: **{result.verdict}**")
                st.metric("Confidence Score", f"{result.confidence}%")
                st.write("**Primary Claim Extracted**")
                st.info(result.primary_claim)
                st.write("**Explanation**")
                st.write(result.explanation)
                st.write("**Source Quality Note**")
                st.write(result.source_note)

st.divider()
st.caption(
    "Prototype note: The model provides probabilistic guidance, not absolute fact-checking."
)
