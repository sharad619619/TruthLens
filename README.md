# TruthLens (Prototype)

TruthLens is a Streamlit-based **Autonomous Misinformation Investigation Agent** that evaluates unstructured text (news, social posts, messages) in real time.

It returns:
- Verdict: `Real`, `Fake`, or `Misleading`
- Confidence score: `0-100`
- Primary claim extraction
- Optional source-quality note (based on provided URL context)
- Short explanation

## Tech Stack
- Frontend: Streamlit
- Backend: Python
- AI Engine / API: Google Gemini API

## Setup
1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and add your Gemini key:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```
4. Run the app:
   ```bash
   streamlit run app.py
   ```

## Deploy (Streamlit Community Cloud)
1. Push this folder to your GitHub repository.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and create a new app.
3. Select your repo and set the entry file to `app.py`.
4. In app settings -> Secrets, add:
   ```toml
   GEMINI_API_KEY="your_new_rotated_key_here"
   ```
5. Deploy and open the generated app URL.

## Security Checklist
- Never commit `.env`.
- Rotate keys if they were shared publicly.
- Keep credentials only in local `.env` (dev) or Streamlit Secrets (prod).

## Notes
- This is a prototype intended for fast validation.
- Outputs are model judgments and may be wrong; use human verification for high-risk decisions.
