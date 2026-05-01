import os
import json
from types import SimpleNamespace

import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError
from PIL import Image, UnidentifiedImageError

from truthlens_ai import TruthLensAnalyzer

# Streamlit raises if no secrets.toml exists; treat that as "no secrets".
def _get_streamlit_secret(key: str) -> str:
    try:
        value = st.secrets.get(key, "")
    except StreamlitSecretNotFoundError:
        return ""
    except Exception:
        return ""
    return str(value or "")

# Load local .env for dev; override so edits take effect on reruns.
load_dotenv(override=True)
# Prefer Streamlit Cloud secrets when deployed.
if not os.getenv("GEMINI_API_KEY"):
    secret_key = _get_streamlit_secret("GEMINI_API_KEY")
    if secret_key:
        os.environ["GEMINI_API_KEY"] = secret_key

st.set_page_config(page_title="TruthLens AI", page_icon="🔍", layout="centered")

# Light blush theme (pink + white/cream).
# Chosen to be soft, friendly, and low eye-strain.
ACCENT = "#E11D48"   # rose
ACCENT2 = "#FB7185"  # pink
DANGER = "#DC2626"
BG0 = "#FFF7FA"      # blush
BG1 = "#FFFDF8"      # cream
CARD = "rgba(255,255,255,0.92)"
BORDER = "rgba(15,23,42,0.10)"
MUTED = "rgba(15,23,42,0.70)"

st.markdown(
    f"""
<style>
  :root {{
    --tl-accent: {ACCENT};
    --tl-accent2: {ACCENT2};
    --tl-danger: {DANGER};
    --tl-bg0: {BG0};
    --tl-bg1: {BG1};
    --tl-text: rgba(31,41,55,0.95);
    --tl-muted: {MUTED};
    --tl-border: {BORDER};
    --tl-card: {CARD};
  }}

  /* App background */
  .stApp {{
    background:
      radial-gradient(1100px 520px at 10% 0%, rgba(225,29,72,0.10), transparent 62%),
      radial-gradient(1000px 540px at 96% 12%, rgba(251,113,133,0.10), transparent 56%),
      linear-gradient(180deg, var(--tl-bg0), var(--tl-bg1));
    color: var(--tl-text);
  }}

  .block-container {{ padding-top: 2.9rem; padding-bottom: 2.75rem; max-width: 920px; }}

  /* Remove default top white strip/header look */
  header[data-testid="stHeader"] {{
    background: transparent !important;
    border-bottom: none !important;
    box-shadow: none !important;
  }}
  [data-testid="stToolbar"] {{
    background: transparent !important;
  }}

  /* Typography */
  h1, h2, h3, p, span, div {{ color: var(--tl-text); }}
  .tl-small {{ font-size: 0.92rem; opacity: 0.85; color: var(--tl-muted); }}

  /* Pills */
  .tl-pill {{
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    border: 1px solid var(--tl-border);
    font-size: 0.85rem;
    opacity: 0.92;
    margin-right: 6px;
    background: rgba(255,255,255,0.70);
    box-shadow: 0 0 0 rgba(0,0,0,0);
  }}

  /* Cards */
  .tl-card {{
    border: 1px solid var(--tl-border);
    border-radius: 16px;
    padding: 14px 14px;
    background: var(--tl-card);
    backdrop-filter: blur(10px);
    box-shadow: 0 12px 26px rgba(15,23,42,0.08);
    transition: transform 180ms ease, box-shadow 220ms ease, border-color 220ms ease;
  }}
  .tl-card:hover {{
    transform: translateY(-3px);
    border-color: rgba(225,29,72,0.22);
    box-shadow: 0 16px 30px rgba(225,29,72,0.10), 0 8px 20px rgba(15,23,42,0.07);
  }}
  .tl-feature-card {{
    min-height: 130px;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
  }}
  .tl-feature-card:nth-of-type(1) {{
    background: linear-gradient(140deg, rgba(255,255,255,0.95), rgba(255,237,243,0.95));
  }}
  .tl-feature-card:nth-of-type(2) {{
    background: linear-gradient(140deg, rgba(255,255,255,0.95), rgba(255,243,247,0.95));
  }}
  .tl-feature-card:nth-of-type(3) {{
    background: linear-gradient(140deg, rgba(255,255,255,0.95), rgba(255,232,240,0.95));
  }}
  .tl-hero-title {{
    font-size: 2.1rem;
    line-height: 1.15;
    margin: 0 0 0.5rem 0;
    letter-spacing: -0.02em;
  }}
  .tl-hero-sub {{
    font-size: 1rem;
    color: var(--tl-muted);
    margin: 0.2rem 0 0.8rem 0;
  }}
  .tl-section-title {{
    margin: 0;
    font-size: 1.02rem;
  }}
  .tl-logo {{
    letter-spacing: 0.02em;
    font-weight: 800;
    color: #9f1239;
    margin-bottom: 0.4rem;
    font-size: 1.05rem;
    line-height: 1.35;
    display: block;
  }}
  .tl-hero-visual {{
    border: 1px solid var(--tl-border);
    border-radius: 16px;
    min-height: 270px;
    background:
      radial-gradient(280px 120px at 22% 20%, rgba(225,29,72,0.18), transparent 65%),
      radial-gradient(320px 180px at 80% 72%, rgba(251,113,133,0.18), transparent 65%),
      linear-gradient(145deg, rgba(255,255,255,0.95), rgba(255,245,248,0.95));
    box-shadow: 0 12px 26px rgba(15,23,42,0.08);
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 16px;
  }}
  .tl-hero-visual h3 {{
    margin: 0;
    font-size: 1.12rem;
  }}
  .tl-hero-visual p {{
    margin: 0.35rem 0 0 0;
    color: var(--tl-muted);
    font-size: 0.92rem;
  }}
  .tl-kpi {{
    border: 1px solid var(--tl-border);
    border-radius: 14px;
    padding: 10px 12px;
    background: rgba(255,255,255,0.8);
    transition: transform 160ms ease, box-shadow 200ms ease, border-color 200ms ease;
  }}
  .tl-kpi:hover {{
    transform: translateY(-2px);
    border-color: rgba(225,29,72,0.22);
    box-shadow: 0 10px 18px rgba(225,29,72,0.10);
  }}
  .tl-kpi-num {{
    font-size: 1.3rem;
    font-weight: 700;
    margin: 0;
  }}
  .tl-kpi-label {{
    margin: 0;
    font-size: 0.84rem;
    color: var(--tl-muted);
  }}

  /* Inputs */
  textarea, input {{
    background: rgba(255,255,255,0.90) !important;
    border-color: var(--tl-border) !important;
  }}

  /* Primary buttons (Streamlit uses different markup per version; cover common cases) */
  button[kind="primary"], .stButton > button {{
    border: 1px solid rgba(225,29,72,0.25) !important;
    background: linear-gradient(
      90deg,
      rgba(225,29,72,0.16),
      rgba(251,113,133,0.16)
    ) !important;
    color: var(--tl-text) !important;
    box-shadow: 0 0 0 rgba(0,0,0,0);
    transition: transform 120ms ease, box-shadow 180ms ease, border-color 180ms ease;
  }}
  button[kind="primary"]:hover, .stButton > button:hover {{
    transform: translateY(-1px);
    border-color: rgba(225,29,72,0.35) !important;
    box-shadow: 0 0 0 1px rgba(225,29,72,0.10), 0 14px 34px rgba(15,23,42,0.10);
  }}

  /* Sidebar */
  section[data-testid="stSidebar"] {{
    background: rgba(255,255,255,0.65);
    border-right: 1px solid var(--tl-border);
  }}

  /* Tabs */
  button[data-baseweb="tab"] {{
    color: var(--tl-muted) !important;
  }}
  button[data-baseweb="tab"][aria-selected="true"] {{
    color: var(--tl-text) !important;
    text-shadow: 0 0 12px rgba(225,29,72,0.12);
  }}

  /* Info/warn/error tweaks */
  div[data-testid="stAlert"] {{
    border-radius: 14px;
    border: 1px solid var(--tl-border);
    background: rgba(255,255,255,0.78);
  }}
</style>
""",
    unsafe_allow_html=True,
)

if "history" not in st.session_state:
    st.session_state.history = []

if "show_app" not in st.session_state:
    st.session_state.show_app = False

if "demo_mode" not in st.session_state:
    st.session_state.demo_mode = False

def _demo_result(input_mode: str = "text"):
    claim = (
        "A major private bank will collapse this week and customers should withdraw funds immediately."
        if input_mode == "text"
        else "A viral screenshot claims a sudden government policy change is effective from tomorrow."
    )
    return SimpleNamespace(
        verdict="Misleading",
        confidence=82,
        credibility_index=64,
        source_reliability=68,
        content_consistency=58,
        language_neutrality=72,
        primary_claim=claim,
        explanation=(
            "The content uses urgency and fear language but lacks verifiable official context. "
            "Similar viral claims often distort partial facts or old announcements."
        ),
        source_note=(
            "This claim is potentially verifiable via trusted financial/news outlets and official notices. "
            "Current indicators suggest caution before acting."
        ),
        verification_sources=[
            {
                "title": "RBI clarifies no unusual banking risk reported this week",
                "link": "https://example.com/rbi-clarification",
                "source": "Official Bulletin (Demo)",
            },
            {
                "title": "Explainer: How to verify viral bank-collapse claims",
                "link": "https://example.com/verification-guide",
                "source": "The Economic Times (Demo)",
            },
            {
                "title": "Fact-check round-up on circulating panic messages",
                "link": "https://example.com/fact-check-roundup",
                "source": "Times of India (Demo)",
            },
        ],
        score_breakdown=[
            "Source evidence is mixed and mostly indirect.",
            "Claim framing is high urgency with limited concrete proof.",
            "Language has persuasive cues that increase misinformation risk.",
            "Some verifiable anchors exist but need authoritative confirmation.",
        ],
    )

if not st.session_state.show_app:
    hero_l, hero_r = st.columns([1.15, 0.85], vertical_alignment="center")
    with hero_l:
        st.markdown(
            """
<div class="tl-logo">TruthLens AI</div>
<p class="tl-pill">AI Credibility Assistant</p>
<h1 class="tl-hero-title">Verify claims before they shape opinions.</h1>
<p class="tl-hero-sub">
TruthLens AI analyzes text and screenshots, computes a credibility index, and shows clear reasoning
with real-time source signals so users can decide faster and smarter.
</p>
""",
            unsafe_allow_html=True,
        )
        cta1, cta2 = st.columns(2)
        with cta1:
            if st.button("Go to Analyzer", type="primary", use_container_width=True):
                st.session_state.demo_mode = False
                st.session_state.show_app = True
                st.rerun()
        with cta2:
            if st.button("Try Demo Workflow", use_container_width=True):
                st.session_state.sample_text = (
                    "Urgent message claims a major bank will collapse this week and asks people "
                    "to withdraw money immediately."
                )
                st.session_state.demo_mode = True
                st.session_state.show_app = True
                st.rerun()
    with hero_r:
        st.markdown(
            """
<div class="tl-hero-visual">
  <div>
    <h3>Signal over noise</h3>
    <p>Evidence-guided checks for text and screenshots in one workflow.</p>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    st.write("")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown('<div class="tl-kpi"><p class="tl-kpi-num">2 Modes</p><p class="tl-kpi-label">Text + Image checks</p></div>', unsafe_allow_html=True)
    with k2:
        st.markdown('<div class="tl-kpi"><p class="tl-kpi-num">0-100</p><p class="tl-kpi-label">Credibility index</p></div>', unsafe_allow_html=True)
    with k3:
        st.markdown('<div class="tl-kpi"><p class="tl-kpi-num">Real-time</p><p class="tl-kpi-label">Source signals</p></div>', unsafe_allow_html=True)
    with k4:
        st.markdown('<div class="tl-kpi"><p class="tl-kpi-num">Explainable</p><p class="tl-kpi-label">Score breakdown</p></div>', unsafe_allow_html=True)

    st.write("")
    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown(
            """
<div class="tl-card tl-feature-card">
  <h4 class="tl-section-title">Claim Extraction</h4>
  <p class="tl-small">Identifies the core factual statement from noisy content.</p>
</div>
""",
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            """
<div class="tl-card tl-feature-card">
  <h4 class="tl-section-title">Credibility Scoring</h4>
  <p class="tl-small">Computes weighted signals for source reliability, consistency, and neutrality.</p>
</div>
""",
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            """
<div class="tl-card tl-feature-card">
  <h4 class="tl-section-title">Actionable Output</h4>
  <p class="tl-small">Returns verdict, confidence, explanation, and downloadable JSON summary.</p>
</div>
""",
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown(
        """
<div class="tl-card">
  <h4 class="tl-section-title">How it works</h4>
  <p class="tl-small">- Submit text or screenshot</p>
  <p class="tl-small">- AI extracts the core claim and evaluates credibility signals</p>
  <p class="tl-small">- You receive verdict, score, explanation, and references</p>
</div>
""",
        unsafe_allow_html=True,
    )
    st.caption("Built by Team Banana | TruthLens AI prototype for real-time credibility analysis.")
    st.stop()

with st.sidebar:
    st.subheader("Controls")
    if st.button("Back to landing", use_container_width=True):
        st.session_state.show_app = False
        st.rerun()
    if st.session_state.demo_mode:
        st.info("Demo mode is ON (static walkthrough).")
        if st.button("Switch to Real Analyzer", use_container_width=True):
            st.session_state.demo_mode = False
            st.rerun()
    else:
        st.success("Real analyzer mode (live).")
    mode = st.radio("Mode", ["Text", "Image"], horizontal=True)
    st.caption("Tip: each analysis may use multiple model calls.")

    with st.expander("Examples", expanded=False):
        text_examples = {
            "Forwarded message": "BREAKING: Drinking hot water every 15 minutes kills coronavirus instantly. Share with everyone.",
            "Headline style": "Government announces free laptops for all students starting tomorrow. Apply via this link.",
            "Market rumor": "A major bank will collapse this week; withdraw your money immediately.",
        }
        chosen = st.selectbox("Load a sample", ["(none)"] + list(text_examples.keys()))
        if chosen != "(none)":
            st.session_state.sample_text = text_examples[chosen]
            st.info("Sample loaded. Switch to Text tab and click Analyze.")

    with st.expander("Recent checks", expanded=True):
        if not st.session_state.history:
            st.caption("No checks yet.")
        else:
            for item in st.session_state.history[:5]:
                st.markdown(f"- **{item['verdict']}** ({item['confidence']}%) — {item['claim']}")

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Clear history", use_container_width=True):
            st.session_state.history = []
            st.rerun()
    with col_b:
        if st.button("Reset page", use_container_width=True):
            for k in ["sample_text"]:
                st.session_state.pop(k, None)
            st.rerun()

st.title("TruthLens AI")
st.caption(
    "Analyze unstructured text (news, social posts, messages) for credibility in real time."
)

with st.expander("How it works", expanded=False):
    st.write(
        "This prototype uses Gemini to extract the core claim, classify content as Real, "
        "Fake, or Misleading, then provide confidence and explanation."
    )
    st.markdown(
        """
<span class="tl-pill">Text</span>
<span class="tl-pill">Images</span>
<span class="tl-pill">Verdict + Confidence</span>
<span class="tl-pill">Claim extraction</span>
""",
        unsafe_allow_html=True,
    )

tabs = st.tabs(["Text check", "Image check"])

def _render_result(result) -> None:
    verdict_color = {
        "Real": "✅",
        "Fake": "❌",
        "Misleading": "⚠️",
    }.get(result.verdict, "⚠️")

    st.subheader("Result")
    top = st.container()
    with top:
        left, right = st.columns([1, 1])
        with left:
            st.markdown(f"### {verdict_color} Verdict: **{result.verdict}**")
        with right:
            st.metric("Confidence", f"{result.confidence}%")

    st.markdown('<div class="tl-card">', unsafe_allow_html=True)
    idx_l, idx_r = st.columns([1, 1])
    with idx_l:
        st.metric("Credibility Index", f"{result.credibility_index}/100")
    with idx_r:
        st.caption("Score signals (0–100)")
        st.write(
            f"- **Source reliability**: {result.source_reliability}\n"
            f"- **Content consistency**: {result.content_consistency}\n"
            f"- **Language neutrality**: {result.language_neutrality}"
        )

    if getattr(result, "score_breakdown", None):
        st.write("**Why this score**")
        for bullet in result.score_breakdown:
            st.write(f"- {bullet}")

    st.write("**Primary Claim Extracted**")
    st.info(result.primary_claim)
    st.write("**Explanation**")
    st.write(result.explanation)
    st.write("**Source Quality Note**")
    st.write(result.source_note)

    if getattr(result, "verification_sources", None):
        st.write("**Real-time sources (titles/links)**")
        for s in result.verification_sources[:6]:
            title = (s.get("title") or "").strip()
            link = (s.get("link") or "").strip()
            source = (s.get("source") or "").strip()
            label = f"{source} — {title}" if source and title else (title or source or link)
            if link:
                st.markdown(f"- [{label}]({link})")
            else:
                st.write(f"- {label}")
    st.write("")
    actions_l, actions_r = st.columns([1, 1])
    with actions_l:
        payload = {
            "verdict": result.verdict,
            "confidence": result.confidence,
            "credibility_index": result.credibility_index,
            "source_reliability": result.source_reliability,
            "content_consistency": result.content_consistency,
            "language_neutrality": result.language_neutrality,
            "primary_claim": result.primary_claim,
            "explanation": result.explanation,
            "source_note": result.source_note,
            "verification_sources": getattr(result, "verification_sources", []),
            "score_breakdown": getattr(result, "score_breakdown", []),
        }
        st.download_button(
            "Download result (JSON)",
            data=json.dumps(payload, ensure_ascii=False, indent=2),
            file_name="truthlens_result.json",
            mime="application/json",
            use_container_width=True,
        )
    with actions_r:
        st.text_area(
            "Copy summary",
            value=f"Verdict: {result.verdict} ({result.confidence}%)\nClaim: {result.primary_claim}\n",
            height=90,
            label_visibility="collapsed",
        )
    st.markdown("</div>", unsafe_allow_html=True)

with tabs[0]:
    st.write("Paste text from a message, post, or news snippet.")
    if mode != "Text":
        st.caption("You selected **Image** in the sidebar. Switch to **Text** to use this tab.")
    input_text = st.text_area(
        "Text",
        height=220,
        value=st.session_state.get("sample_text", ""),
        placeholder="Example: forwarded WhatsApp message, social post caption, breaking headline...",
        label_visibility="collapsed",
    )
    use_sources = st.toggle("Use real-time sources", value=True, key="use_sources_text")
    analyze_clicked = st.button("Analyze text", type="primary", use_container_width=True)

    if analyze_clicked:
        trimmed_text = input_text.strip()
        if not trimmed_text:
            st.warning("Please enter some text first.")
        else:
            progress = st.progress(0, text="Preparing analysis…")
            progress.progress(20, text="Extracting the primary claim…")
            if st.session_state.demo_mode:
                progress.progress(55, text="Collecting verifiable sources (demo)…")
                progress.progress(85, text="Computing credibility index (demo)…")
                result = _demo_result("text")
                progress.progress(100, text="Done.")
                progress.empty()
                st.info("Demo workflow: this output is static for presentation.")
                st.session_state.history.insert(
                    0,
                    {
                        "verdict": result.verdict,
                        "confidence": result.confidence,
                        "claim": result.primary_claim[:80] + ("…" if len(result.primary_claim) > 80 else ""),
                    },
                )
                _render_result(result)
            else:
                with st.spinner("Analyzing..."):
                    try:
                        analyzer = TruthLensAnalyzer()
                        progress.progress(60, text="Assessing credibility…")
                        result = analyzer.analyze_text(trimmed_text, use_realtime_sources=use_sources)
                    except Exception as exc:
                        progress.empty()
                        st.error(f"Analysis failed: {exc}")
                    else:
                        progress.progress(100, text="Done.")
                        progress.empty()
                        st.session_state.history.insert(
                            0,
                            {
                                "verdict": result.verdict,
                                "confidence": result.confidence,
                                "claim": result.primary_claim[:80] + ("…" if len(result.primary_claim) > 80 else ""),
                            },
                        )
                        _render_result(result)

with tabs[1]:
    st.write("Upload a screenshot/photo containing the claim you want to verify.")
    if mode != "Image":
        st.caption("You selected **Text** in the sidebar. Switch to **Image** to use this tab.")
    uploaded = st.file_uploader(
        "Upload image",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=False,
    )

    image_obj = None
    if uploaded is not None:
        try:
            image_obj = Image.open(uploaded).convert("RGB")
        except UnidentifiedImageError:
            st.error("That file doesn't look like a supported image.")
            image_obj = None

    if image_obj is not None:
        st.image(image_obj, caption="Uploaded image", use_container_width=True)

    use_sources_img = st.toggle("Use real-time sources", value=True, key="use_sources_image")
    analyze_image_clicked = st.button(
        "Analyze image", type="primary", use_container_width=True, disabled=image_obj is None
    )
    if analyze_image_clicked and image_obj is not None:
        progress = st.progress(0, text="Preparing image…")
        progress.progress(35, text="Extracting claim from the image…")
        if st.session_state.demo_mode:
            progress.progress(65, text="Matching image claim with references (demo)…")
            progress.progress(90, text="Generating explainable verdict (demo)…")
            result = _demo_result("image")
            progress.progress(100, text="Done.")
            progress.empty()
            st.info("Demo workflow: this output is static for presentation.")
            st.session_state.history.insert(
                0,
                {
                    "verdict": result.verdict,
                    "confidence": result.confidence,
                    "claim": result.primary_claim[:80] + ("…" if len(result.primary_claim) > 80 else ""),
                },
            )
            _render_result(result)
        else:
            with st.spinner("Analyzing image..."):
                try:
                    analyzer = TruthLensAnalyzer()
                    progress.progress(75, text="Assessing credibility…")
                    result = analyzer.analyze_image(image_obj, use_realtime_sources=use_sources_img)
                except Exception as exc:
                    progress.empty()
                    st.error(f"Analysis failed: {exc}")
                else:
                    progress.progress(100, text="Done.")
                    progress.empty()
                    st.session_state.history.insert(
                        0,
                        {
                            "verdict": result.verdict,
                            "confidence": result.confidence,
                            "claim": result.primary_claim[:80] + ("…" if len(result.primary_claim) > 80 else ""),
                        },
                    )
                    _render_result(result)

st.divider()
st.caption(
    "Prototype note: The model provides probabilistic guidance, not absolute fact-checking."
)
