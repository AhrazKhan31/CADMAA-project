# agents/rag_agent.py
import os
import json
import re
import google.generativeai as genai
from google.adk.agents import LlmAgent
from google.adk.tools.google_search_tool import GoogleSearchTool

genai.configure(api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))

# Ticker → company name map for better search context
TICKER_COMPANY_MAP = {
    "AAPL": "Apple", "MSFT": "Microsoft", "GOOGL": "Google", "GOOG": "Google",
    "AMZN": "Amazon", "META": "Meta", "NVDA": "Nvidia", "TSLA": "Tesla",
    "NFLX": "Netflix", "AMD": "AMD", "INTC": "Intel", "JPM": "JPMorgan",
    "BABA": "Alibaba", "UBER": "Uber", "CRM": "Salesforce", "PYPL": "PayPal",
}


def analyze_sentiment(ticker: str, headlines: list) -> dict:
    """
    Step 2: Score sentiment from a list of headlines using Gemini.
    Pure text-in / JSON-out — no search calls inside here.
    """
    if not headlines:
        return {
            "sentiment_score": 0.0,
            "confidence": 0.1,
            "label": "NEUTRAL",
            "summary": "No headlines found.",
        }

    headlines_text = "\n".join(f"- {h}" for h in headlines[:15])

    prompt = f"""You are a financial sentiment analyst.
Analyze the following recent news headlines about {ticker} and return ONLY a JSON object — no markdown, no extra text.

Headlines:
{headlines_text}

Return exactly this structure:
{{
  "sentiment_score": <float -1.0 to 1.0>,
  "confidence": <float 0.0 to 1.0>,
  "label": "POSITIVE" | "NEGATIVE" | "NEUTRAL",
  "summary": "<one sentence describing the dominant news theme>"
}}

Rules:
- confidence > 0.7 only when 5+ headlines clearly agree in one direction
- confidence < 0.4 when headlines conflict or fewer than 3 are available
- Major events (earnings beat/miss, FDA approval, lawsuit, acquisition) push score toward ±0.7 or beyond
- label must be consistent with the sign of sentiment_score
"""

    try:
        model = genai.GenerativeModel("gemini-3.1-flash-lite")
        response = model.generate_content(prompt)
        raw = response.text.strip()
        raw = re.sub(r"^```(?:json)?", "", raw).strip()
        raw = re.sub(r"```$", "", raw).strip()
        result = json.loads(raw)

        result["sentiment_score"] = max(-1.0, min(1.0, float(result.get("sentiment_score", 0.0))))
        result["confidence"]      = max(0.0,  min(1.0, float(result.get("confidence", 0.3))))
        result["label"]           = result.get("label", "NEUTRAL")
        result["summary"]         = result.get("summary", "")
        return result

    except Exception as e:
        return {
            "sentiment_score": 0.0,
            "confidence": 0.2,
            "label": "NEUTRAL",
            "summary": f"Sentiment scoring failed: {str(e)[:120]}",
        }


def get_news_sentiment(ticker: str, company_name: str = "") -> dict:
    """
    Full two-step RAG sentiment pipeline.

    Step 1 — Ask Gemini to recall/summarize recent news headlines for the ticker.
              Uses standard google-generativeai SDK (no Vertex AI grounding needed).
    Step 2 — Score those headlines with analyze_sentiment() via a second Gemini call.

    Returns:
        {
            "ticker":          str,
            "sentiment_score": float  (-1.0 to 1.0),
            "confidence":      float  (0.0 to 1.0),
            "label":           str    ("POSITIVE" | "NEGATIVE" | "NEUTRAL"),
            "summary":         str,
            "headlines_found": int,
        }

    Called directly from notebooks and from the controller's signal generation cell.
    Key name is "confidence" (NOT "sentiment_confidence") — use this in synthesize_decisions().
    """
    if not company_name:
        company_name = TICKER_COMPANY_MAP.get(ticker.upper(), ticker)

    # ── Step 1: Fetch headlines ───────────────────────────────────────────────
    fetch_prompt = f"""You are a financial news aggregator.
List up to 12 recent notable news items or developments about {company_name} ({ticker}) stock.
Focus on: earnings reports, analyst rating changes, product launches, M&A, regulatory events, macro impacts.

Return ONLY a valid JSON array of strings — no markdown, no explanation.
Each string must be under 15 words and must NOT contain commas inside the headline text.
If no relevant news is available, return an empty array: []

Example: ["Apple beats Q2 earnings estimates by 8%", "Analyst upgrades AAPL to Buy target"]
"""

    try:
        model = genai.GenerativeModel("gemini-3.1-flash-lite")
        response = model.generate_content(fetch_prompt)
        raw = response.text.strip()
        raw = re.sub(r"^```(?:json)?", "", raw).strip()
        raw = re.sub(r"```$", "", raw).strip()

        # ── Robust JSON parse with multiple fallback strategies ───────────
        headlines = []

        if raw.startswith("["):
            # Strategy 1: clean parse
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    headlines = parsed
            except json.JSONDecodeError:
                # Strategy 2: truncate at last clean array boundary and retry
                last_bracket = raw.rfind('"]')
                if last_bracket != -1:
                    try:
                        parsed = json.loads(raw[:last_bracket + 2] + "]")
                        if isinstance(parsed, list):
                            headlines = parsed
                    except json.JSONDecodeError:
                        pass

            # Strategy 3: regex extraction — pull anything between quotes
            if not headlines:
                import re as _re
                headlines = _re.findall(r'"([^"]{5,120})"', raw)

        # Sanitize: keep only strings, strip to 120 chars to avoid future overflows
        headlines = [
            str(h).strip()[:120]
            for h in headlines
            if isinstance(h, str) and len(h.strip()) > 5
        ]

    except Exception as e:
        return {
            "ticker":               ticker,
            "sentiment_score":      0.0,
            "confidence":           0.15,
            "sentiment_confidence": 0.15,   # ← add this line
            "label":                "NEUTRAL",
            "summary":              f"Headline fetch failed: {str(e)[:120]}",
            "headlines_found":      0,
        }

    # ── Step 2: Score sentiment ───────────────────────────────────────────────
    sentiment = analyze_sentiment(ticker, headlines)

    return {
        "ticker":               ticker,
        "sentiment_score":      sentiment["sentiment_score"],
        "confidence":           sentiment["confidence"],        # canonical key
        "sentiment_confidence": sentiment["confidence"],        # alias for controller compatibility
        "label":                sentiment["label"],
        "summary":              sentiment["summary"],
        "headlines_found":      len(headlines),
    }


# ── ADK LlmAgent wrapper ──────────────────────────────────────────────────────

rag_agent = LlmAgent(
    name="contextual_rag_agent",
    model="gemini-3.1-flash-lite",
    description="Fetches recent financial news and scores market sentiment using Gemini.",
    instruction="""You are a financial research analyst.
    For any stock or market query:
    1. Call get_news_sentiment(ticker, company_name) to fetch and score recent news.
    2. Report the sentiment_score (-1.0 to 1.0), confidence, and label (POSITIVE/NEGATIVE/NEUTRAL).
    3. Quote the summary sentence from the result.
    4. Note how many headlines were found — fewer headlines = lower reliability.
    5. Flag if confidence < 0.4 as LOW CONFIDENCE — treat with caution.""",
    tools=[get_news_sentiment, GoogleSearchTool],
)
