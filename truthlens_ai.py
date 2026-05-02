import ast
import base64
import io
import json
import os
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote_plus
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from PIL import Image


@dataclass
class AnalysisResult:
    verdict: str
    confidence: int
    credibility_index: int
    source_reliability: int
    content_consistency: int
    language_neutrality: int
    explanation: str
    primary_claim: str
    source_note: str
    verification_sources: list[dict[str, str]]
    score_breakdown: list[str]


class TruthLensAnalyzer:
    """Autonomous Misinformation Investigation Agent for unstructured text and images."""

    TRUSTED_SOURCES = [
        "Reuters",
        "Associated Press (AP)",
        "BBC",
        "The Hindu",
        "The Indian Express",
        "Hindustan Times",
        "Times of India",
        "The Economic Times",
        "NDTV",
        "Bloomberg",
    ]

    TRUSTED_DOMAINS = [
        "reuters.com",
        "apnews.com",
        "bbc.co.uk",
        "bbc.com",
        "thehindu.com",
        "indianexpress.com",
        "hindustantimes.com",
        "timesofindia.indiatimes.com",
        "economictimes.indiatimes.com",
        "ndtv.com",
        "bloomberg.com",
    ]

    def __init__(self, model: str = "gemini-2.0-flash") -> None:
        raw_key = os.getenv("GEMINI_API_KEY")
        if not raw_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Add it to your environment or .env file."
            )

        # Guard against common .env formatting mistakes without ever printing the secret.
        api_key = str(raw_key).strip()
        api_key = api_key.strip('"').strip("'").strip()
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is empty after trimming. Check for quotes/spaces in `.env`."
            )
        if "GEMINI_API_KEY=" in api_key:
            raise ValueError(
                "GEMINI_API_KEY value looks like you pasted the full `GEMINI_API_KEY=...` line "
                "into the value. In `.env`, it should be only the key after the equals sign."
            )
        if any(ch.isspace() for ch in api_key):
            raise ValueError(
                "GEMINI_API_KEY contains whitespace. Remove spaces/newlines from the value in `.env`."
            )

        self.api_key = api_key
        self.preferred_models = [
            model,
            "gemini-2.0-flash",
            "gemini-2.0-flash-lite",
            "gemini-flash-latest",
        ]

    def _image_to_data_url(self, image: Image.Image) -> str:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    def _parse_json_safely(self, text: str) -> dict:
        cleaned = text.strip()
        cleaned = cleaned.removeprefix("```json").removesuffix("```").strip()
        # Keep the main JSON object if the model wraps extra commentary.
        if "{" in cleaned and "}" in cleaned:
            cleaned = cleaned[cleaned.find("{"): cleaned.rfind("}") + 1]
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        # Fallback for Python-dict style output with single quotes.
        try:
            parsed = ast.literal_eval(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        # Last attempt: normalize simple single-quoted keys/values.
        normalized = re.sub(r"'([^']+)'\s*:", r'"\1":', cleaned)
        normalized = re.sub(r":\s*'([^']*)'", r': "\1"', normalized)
        parsed = json.loads(normalized)
        if not isinstance(parsed, dict):
            raise ValueError("Model output is not a JSON object")
        return parsed

    def _generate_json_response(
        self, system_instruction: str, prompt: str, image: Image.Image | None = None
    ) -> dict:
        last_error = None
        for model_name in self.preferred_models:
            try:
                llm = ChatGoogleGenerativeAI(
                    model=model_name,
                    google_api_key=self.api_key,
                    temperature=0.2,
                )
                content: list[dict[str, object]] = [{"type": "text", "text": prompt}]
                if image is not None:
                    content.append(
                        {
                            "type": "image_url",
                            "image_url": self._image_to_data_url(image),
                        }
                    )
                messages = [
                    SystemMessage(content=system_instruction),
                    HumanMessage(content=content),
                ]
                response = llm.invoke(messages)
                raw_output = str(response.content or "").strip()
                return self._parse_json_safely(raw_output)
            except Exception as exc:
                last_error = exc
                continue

        message = f"{last_error}"
        if "API_KEY_INVALID" in message or "API key not valid" in message:
            raise RuntimeError(
                "Gemini rejected the API key (API_KEY_INVALID). "
                "Make sure `GEMINI_API_KEY` in your local `.env` is the *new rotated* key, "
                "and that the Generative Language / Gemini API is enabled for that key/project."
            ) from last_error

        raise RuntimeError(
            f"No supported Gemini model worked for LangChain invoke. Last error: {last_error}"
        ) from last_error

    def _generate_plain_text(self, system_instruction: str, prompt: str) -> str:
        last_error = None
        for model_name in self.preferred_models:
            try:
                llm = ChatGoogleGenerativeAI(
                    model=model_name,
                    google_api_key=self.api_key,
                    temperature=0.35,
                )
                response = llm.invoke(
                    [
                        SystemMessage(content=system_instruction),
                        HumanMessage(content=prompt),
                    ]
                )
                text = str(response.content or "").strip()
                if text:
                    return text
            except Exception as exc:
                last_error = exc
                continue
        raise RuntimeError(
            f"Could not generate text. Last error: {last_error}"
        ) from last_error

    def generate_shareable_fact_check(
        self,
        primary_claim: str,
        verdict: str,
        confidence: int,
        explanation: str,
    ) -> str:
        prompt = f'''Write exactly ONE compact paragraph (max ~700 characters) suitable for pasting into WhatsApp.
No bullet points. No title line. Neutral, factual tone. Mention that this was checked with an autonomous investigation agent.
Include: what claim was assessed, that it appears credible or supported (verdict: {verdict}, confidence {confidence}%), one short reason from the reasoning, and a brief nudge to double-check official sources if the topic is sensitive.

Claim: {primary_claim}
Verdict: {verdict}
Confidence: {confidence}%
Reasoning: {explanation}
'''
        return self._generate_plain_text(
            "You are TruthLens, an Autonomous Misinformation Investigation Agent. Output only the paragraph, no quotes.",
            prompt,
        )

    def _fetch_realtime_sources(self, query: str, limit: int = 6) -> list[dict[str, str]]:
        """
        Real-time sources via Google News RSS search.
        Returns a list of {title, link, source}.
        """
        q = quote_plus(query[:180])
        rss_url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
        req = Request(
            rss_url,
            headers={
                "User-Agent": "Mozilla/5.0 (TruthLensAI; +https://example.com) Python",
                "Accept": "application/rss+xml,application/xml;q=0.9,*/*;q=0.8",
            },
        )
        try:
            with urlopen(req, timeout=8) as resp:
                raw = resp.read()
        except Exception:
            return []

        try:
            root = ET.fromstring(raw)
        except Exception:
            return []

        items: list[dict[str, str]] = []
        for item in root.findall("./channel/item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            source = ""
            src_el = item.find("{http://search.yahoo.com/mrss/}source")
            if src_el is not None and (src_el.text or "").strip():
                source = (src_el.text or "").strip()

            if title and link:
                items.append({"title": title, "link": link, "source": source})
            if len(items) >= limit:
                break
        return items

    def _coerce_int(self, value: Any, default: int) -> int:
        try:
            return int(value)
        except Exception:
            return default

    def _clamp_0_100(self, x: int) -> int:
        return max(0, min(100, x))

    def analyze_text(self, text: str, use_realtime_sources: bool = True) -> AnalysisResult:
        sources = self._fetch_realtime_sources(text) if use_realtime_sources else []
        trusted_sources = ", ".join(self.TRUSTED_SOURCES)
        sources_json = json.dumps(sources, ensure_ascii=False, indent=2)
        prompt = f"""
Analyze the credibility of the following content and return ONLY valid JSON.

Text:
\"\"\"{text}\"\"\"

Trusted sources to prioritize when thinking about verifiability (do not claim you actually browsed them):
\"\"\"{trusted_sources}\"\"\"

Real-time headlines/results (may be empty; do not over-trust titles alone):
{sources_json}

Rules:
- verdict must be exactly one of: "Real", "Fake", "Misleading"
- confidence must be an integer from 0 to 100
- credibility_index must be an integer 0-100 (overall)
- source_reliability/content_consistency/language_neutrality must each be integers 0-100
- score_breakdown must be 3-6 short bullet strings (no markdown)
- primary_claim should be a single sentence claim extracted from the input

JSON schema:
{{
  "verdict": "Real | Fake | Misleading",
  "confidence": 0,
  "credibility_index": 0,
  "source_reliability": 0,
  "content_consistency": 0,
  "language_neutrality": 0,
  "primary_claim": "...",
  "explanation": "...",
  "source_note": "...",
  "verification_sources": [{{"title":"...","link":"...","source":"..."}}],
  "score_breakdown": ["..."]
}}
"""
        parsed = self._generate_json_response(
            "You are TruthLens, an Autonomous Misinformation Investigation Agent. Respond with strict JSON only.",
            prompt,
        )

        verdict = parsed.get("verdict", "Misleading")
        if verdict not in {"Real", "Fake", "Misleading"}:
            verdict = "Misleading"

        confidence = self._clamp_0_100(self._coerce_int(parsed.get("confidence", 50), 50))
        credibility_index = self._clamp_0_100(
            self._coerce_int(parsed.get("credibility_index", confidence), confidence)
        )
        source_reliability = self._clamp_0_100(
            self._coerce_int(parsed.get("source_reliability", 50), 50)
        )
        content_consistency = self._clamp_0_100(
            self._coerce_int(parsed.get("content_consistency", 50), 50)
        )
        language_neutrality = self._clamp_0_100(
            self._coerce_int(parsed.get("language_neutrality", 50), 50)
        )

        primary_claim = str(parsed.get("primary_claim", "")).strip()
        if not primary_claim:
            primary_claim = text[:220].strip()

        explanation = str(parsed.get("explanation", "No explanation provided.")).strip()
        if not explanation:
            explanation = "No explanation provided."

        source_note = str(parsed.get("source_note", "")).strip()
        if not source_note:
            source_note = "No source-quality note provided."

        verification_sources = parsed.get("verification_sources", [])
        if not isinstance(verification_sources, list):
            verification_sources = []
        safe_sources: list[dict[str, str]] = []
        for s in verification_sources[:8]:
            if isinstance(s, dict):
                title = str(s.get("title", "")).strip()
                link = str(s.get("link", "")).strip()
                source = str(s.get("source", "")).strip()
                if title or link or source:
                    safe_sources.append({"title": title, "link": link, "source": source})

        score_breakdown = parsed.get("score_breakdown", [])
        if not isinstance(score_breakdown, list):
            score_breakdown = []
        score_breakdown = [str(x).strip() for x in score_breakdown if str(x).strip()][:6]

        return AnalysisResult(
            verdict=verdict,
            confidence=confidence,
            credibility_index=credibility_index,
            source_reliability=source_reliability,
            content_consistency=content_consistency,
            language_neutrality=language_neutrality,
            explanation=explanation,
            primary_claim=primary_claim,
            source_note=source_note,
            verification_sources=safe_sources,
            score_breakdown=score_breakdown,
        )

    def analyze_image(
        self, image: Image.Image, use_realtime_sources: bool = True
    ) -> AnalysisResult:
        trusted_sources = ", ".join(self.TRUSTED_SOURCES)
        # For images, we don't have a safe text query until the model extracts it.
        # We'll still pass an empty sources list to keep schema stable.
        sources: list[dict[str, str]] = []
        sources_json = json.dumps(sources, ensure_ascii=False, indent=2)
        prompt = f"""
You are given an image (photo/screenshot/poster/news clipping).

Tasks:
1) Extract the single most important factual claim visible in the image.
2) Judge credibility: Real / Fake / Misleading.
3) Provide confidence and a concise explanation.

Trusted sources to prioritize when thinking about verifiability (do not claim you actually browsed them):
\"\"\"{trusted_sources}\"\"\"

Real-time headlines/results (may be empty; do not over-trust titles alone):
{sources_json}

Rules:
- verdict must be exactly one of: "Real", "Fake", "Misleading"
- confidence must be an integer from 0 to 100
- credibility_index must be an integer 0-100 (overall)
- source_reliability/content_consistency/language_neutrality must each be integers 0-100
- score_breakdown must be 3-6 short bullet strings (no markdown)
- explanation should be concise (2-4 sentences) and focus on why
- source_note should mention whether this claim is typically verifiable via trusted outlets, and if not, what would be needed (1-2 sentences)

Return ONLY valid JSON with this schema:
{{
  "verdict": "Real | Fake | Misleading",
  "confidence": 0,
  "primary_claim": "...",
  "credibility_index": 0,
  "source_reliability": 0,
  "content_consistency": 0,
  "language_neutrality": 0,
  "explanation": "...",
  "source_note": "..."
  ,"verification_sources": [{{"title":"...","link":"...","source":"..."}}]
  ,"score_breakdown": ["..."]
}}
"""
        parsed = self._generate_json_response(
            "You are TruthLens, an Autonomous Misinformation Investigation Agent. Respond with strict JSON only.",
            prompt,
            image=image,
        )

        verdict = parsed.get("verdict", "Misleading")
        if verdict not in {"Real", "Fake", "Misleading"}:
            verdict = "Misleading"

        confidence = self._clamp_0_100(self._coerce_int(parsed.get("confidence", 50), 50))
        credibility_index = self._clamp_0_100(
            self._coerce_int(parsed.get("credibility_index", confidence), confidence)
        )
        source_reliability = self._clamp_0_100(
            self._coerce_int(parsed.get("source_reliability", 50), 50)
        )
        content_consistency = self._clamp_0_100(
            self._coerce_int(parsed.get("content_consistency", 50), 50)
        )
        language_neutrality = self._clamp_0_100(
            self._coerce_int(parsed.get("language_neutrality", 50), 50)
        )

        primary_claim = str(parsed.get("primary_claim", "")).strip()
        if not primary_claim:
            primary_claim = "No claim extracted from image."

        explanation = str(parsed.get("explanation", "No explanation provided.")).strip()
        if not explanation:
            explanation = "No explanation provided."

        source_note = str(parsed.get("source_note", "")).strip()
        if not source_note:
            source_note = "No source-quality note provided."

        verification_sources = parsed.get("verification_sources", [])
        if not isinstance(verification_sources, list):
            verification_sources = []
        safe_sources: list[dict[str, str]] = []
        for s in verification_sources[:8]:
            if isinstance(s, dict):
                title = str(s.get("title", "")).strip()
                link = str(s.get("link", "")).strip()
                source = str(s.get("source", "")).strip()
                if title or link or source:
                    safe_sources.append({"title": title, "link": link, "source": source})

        score_breakdown = parsed.get("score_breakdown", [])
        if not isinstance(score_breakdown, list):
            score_breakdown = []
        score_breakdown = [str(x).strip() for x in score_breakdown if str(x).strip()][:6]

        # If requested, do a second-phase real-time fetch using the extracted claim.
        # This is optional and can be disabled to save time/quota/network.
        if use_realtime_sources and primary_claim and primary_claim != "No claim extracted from image.":
            sources = self._fetch_realtime_sources(primary_claim)
            if sources and not safe_sources:
                safe_sources = sources[:6]

        return AnalysisResult(
            verdict=verdict,
            confidence=confidence,
            credibility_index=credibility_index,
            source_reliability=source_reliability,
            content_consistency=content_consistency,
            language_neutrality=language_neutrality,
            explanation=explanation,
            primary_claim=primary_claim,
            source_note=source_note,
            verification_sources=safe_sources,
            score_breakdown=score_breakdown,
        )


# Approximate public signal dimensions (domains + live index + composite scores).
PUBLIC_SIGNAL_COUNT = len(TruthLensAnalyzer.TRUSTED_DOMAINS) + 1
