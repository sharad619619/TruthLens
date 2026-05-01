import json
import os
from dataclasses import dataclass

import google.generativeai as genai


@dataclass
class AnalysisResult:
    verdict: str
    confidence: int
    explanation: str
    primary_claim: str
    source_note: str


class TruthLensAnalyzer:
    """AI credibility analyzer for unstructured text."""

    def __init__(self, model: str = "gemini-2.0-flash") -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Add it to your environment or .env file."
            )
        genai.configure(api_key=api_key)
        self.preferred_models = [
            model,
            "gemini-2.0-flash",
            "gemini-2.0-flash-lite",
            "gemini-flash-latest",
        ]

    def _generate_json_response(self, system_instruction: str, prompt: str) -> dict:
        last_error = None
        for model_name in self.preferred_models:
            try:
                model = genai.GenerativeModel(model_name=model_name)
                response = model.generate_content(
                    [system_instruction, prompt],
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.2,
                        response_mime_type="application/json",
                    ),
                )
                raw_output = (response.text or "").strip()
                cleaned_output = (
                    raw_output.removeprefix("```json").removesuffix("```").strip()
                )
                return json.loads(cleaned_output)
            except Exception as exc:
                last_error = exc
                continue

        raise RuntimeError(
            f"No supported Gemini model worked for generateContent. Last error: {last_error}"
        )

    def _extract_primary_claim(self, text: str) -> str:
        prompt = f"""
Extract the single most important factual claim from this text.
Return ONLY valid JSON with this schema:
{{
  "primary_claim": "..."
}}

Text:
\"\"\"{text}\"\"\"
"""
        parsed = self._generate_json_response(
            "You extract factual claims. Respond with strict JSON only.",
            prompt,
        )
        primary_claim = str(parsed.get("primary_claim", "")).strip()
        return primary_claim or text[:220].strip()

    def analyze_text(self, text: str, source_url: str = "") -> AnalysisResult:
        primary_claim = self._extract_primary_claim(text)
        prompt = f"""
Analyze the credibility of the following text and return ONLY valid JSON.

Text:
\"\"\"{text}\"\"\"

Primary claim identified from the text:
\"\"\"{primary_claim}\"\"\"

Source URL (if provided):
\"\"\"{source_url or "Not provided"}\"\"\"

Rules:
- verdict must be exactly one of: "Real", "Fake", "Misleading"
- confidence must be an integer from 0 to 100
- explanation should be concise (2-4 sentences) and focus on why
- source_note should briefly describe how source quality impacts trust (1-2 sentences)

JSON schema:
{{
  "verdict": "Real | Fake | Misleading",
  "confidence": 0,
  "explanation": "...",
  "source_note": "..."
}}
"""
        parsed = self._generate_json_response(
            "You are TruthLens AI, a misinformation analyst. Respond with strict JSON only.",
            prompt,
        )

        verdict = parsed.get("verdict", "Misleading")
        if verdict not in {"Real", "Fake", "Misleading"}:
            verdict = "Misleading"

        try:
            confidence = int(parsed.get("confidence", 50))
        except (TypeError, ValueError):
            confidence = 50
        confidence = max(0, min(100, confidence))

        explanation = str(parsed.get("explanation", "No explanation provided.")).strip()
        if not explanation:
            explanation = "No explanation provided."

        source_note = str(parsed.get("source_note", "")).strip()
        if not source_note:
            source_note = "No source-quality note provided."

        return AnalysisResult(
            verdict=verdict,
            confidence=confidence,
            explanation=explanation,
            primary_claim=primary_claim,
            source_note=source_note,
        )
