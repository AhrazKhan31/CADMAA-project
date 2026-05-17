# agents/market_agent.py
from google.adk.agents import LlmAgent
import google.generativeai as genai      # ← correct library (not google.genai)
import pandas as pd
import pandas_ta as ta
import yfinance as yf
import json
import re
import os

# Configure Gemini using your existing env variable
genai.configure(api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))

# ── Step 1: Pure quant logic — compute indicators ─────────────────────────────

def compute_indicators(ticker: str, period: str = "3mo") -> dict:
    """Fetch OHLCV data and compute RSI, MACD, and Bollinger Bands."""
    df = yf.download(ticker, period=period, progress=False)

    # Fix MultiIndex columns returned by yfinance
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.ta.rsi(append=True)
    df.ta.macd(append=True)
    df.ta.bbands(append=True)

    latest = df.iloc[-1]
    close  = float(latest["Close"])

    # Bollinger Band position: 0 = at lower band, 1 = at upper band
    bb_upper = latest.get("BBU_20_2.0_2.0") or latest.get("BBU_20_2.0")
    bb_lower = latest.get("BBL_20_2.0_2.0") or latest.get("BBL_20_2.0")
    bb_pos   = None
    if bb_upper and bb_lower and (float(bb_upper) - float(bb_lower)) != 0:
        bb_pos = round((close - float(bb_lower)) / (float(bb_upper) - float(bb_lower)), 3)

    return {
        "ticker":      ticker,
        "close":       round(close, 2),
        "rsi":         round(float(latest.get("RSI_14", 50)), 2),
        "macd":        round(float(latest.get("MACD_12_26_9", 0)), 4),
        "macd_signal": round(float(latest.get("MACDs_12_26_9", 0)), 4),
        "macd_hist":   round(float(latest.get("MACDh_12_26_9", 0)), 4),
        "bb_position": bb_pos,
    }

# ── Step 2: Rule-based pre-score ──────────────────────────────────────────────

def rule_based_prescore(indicators: dict) -> dict:
    """Lightweight rule engine — produces a preliminary signal for Gemini context."""
    rsi       = indicators["rsi"]
    macd      = indicators["macd"]
    macd_sig  = indicators["macd_signal"]
    macd_hist = indicators["macd_hist"]
    bb_pos    = indicators["bb_position"]

    scores = {}

    # RSI
    if rsi < 30:
        scores["rsi"] = ("STRONG_BUY", 0.85)
    elif rsi < 40:
        scores["rsi"] = ("BUY", 0.65)
    elif rsi > 70:
        scores["rsi"] = ("STRONG_SELL", 0.85)
    elif rsi > 60:
        scores["rsi"] = ("SELL", 0.65)
    else:
        scores["rsi"] = ("NEUTRAL", 0.40)

    # MACD crossover + histogram momentum
    if macd > macd_sig and macd_hist > 0:
        scores["macd"] = ("BUY", 0.70) if macd_hist > 0.05 else ("BUY", 0.55)
    elif macd < macd_sig and macd_hist < 0:
        scores["macd"] = ("SELL", 0.70) if macd_hist < -0.05 else ("SELL", 0.55)
    else:
        scores["macd"] = ("NEUTRAL", 0.40)

    # Bollinger Band position
    if bb_pos is not None:
        if bb_pos < 0.15:
            scores["bb"] = ("BUY", 0.65)
        elif bb_pos > 0.85:
            scores["bb"] = ("SELL", 0.65)
        else:
            scores["bb"] = ("NEUTRAL", 0.40)
    else:
        scores["bb"] = ("NEUTRAL", 0.30)

    # Tally votes
    vote_map = {"STRONG_BUY": "BUY", "BUY": "BUY",
                "STRONG_SELL": "SELL", "SELL": "SELL", "NEUTRAL": "HOLD"}
    votes      = [vote_map[v[0]] for v in scores.values()]
    buy_votes  = votes.count("BUY")
    sell_votes = votes.count("SELL")

    if buy_votes >= 2:
        prelim = "BUY"
    elif sell_votes >= 2:
        prelim = "SELL"
    else:
        prelim = "HOLD"

    avg_conf = round(sum(v[1] for v in scores.values()) / len(scores), 3)

    return {
        "preliminary_signal":  prelim,
        "avg_rule_confidence": avg_conf,
        "component_scores":    {k: {"signal": v[0], "confidence": v[1]}
                                 for k, v in scores.items()},
    }

# ── Step 3: Gemini AI interpretation ─────────────────────────────────────────

def gemini_interpret(indicators: dict, prescore: dict) -> dict:
    """Calls Gemini to reason about the trade and return a structured JSON decision."""

    prompt = f"""
You are a quantitative equity analyst. You have been given technical indicator
data and a rule-based pre-score for {indicators['ticker']}. Your job is to:
1. Reason through the indicators step by step.
2. Identify any conflicting signals and explain how to reconcile them.
3. Return a final trading decision as valid JSON.

=== INDICATOR DATA ===
Ticker:        {indicators['ticker']}
Close Price:   ${indicators['close']}
RSI (14):      {indicators['rsi']}
MACD:          {indicators['macd']}
MACD Signal:   {indicators['macd_signal']}
MACD Hist:     {indicators['macd_hist']}
BB Position:   {indicators['bb_position']} (0=lower band, 1=upper band)

=== RULE-BASED PRE-SCORE ===
Preliminary Signal:   {prescore['preliminary_signal']}
Avg Rule Confidence:  {prescore['avg_rule_confidence']}
RSI component:        {prescore['component_scores']['rsi']}
MACD component:       {prescore['component_scores']['macd']}
BB component:         {prescore['component_scores']['bb']}

=== YOUR TASK ===
Analyze the above. Return ONLY a JSON object (no markdown, no extra text) with:
{{
  "signal":     "BUY" | "SELL" | "HOLD",
  "confidence": <float 0.0-1.0>,
  "reasoning":  "<2-3 sentence explanation of the decision>",
  "risk_note":  "<one sentence on the key risk to this call>"
}}
"""

    try:
        model    = genai.GenerativeModel("gemini-3.1-flash-lite")
        response = model.generate_content(prompt)
        raw      = response.text.strip()

        # Strip markdown fences if present
        raw = re.sub(r"^```(?:json)?", "", raw).strip()
        raw = re.sub(r"```$",          "", raw).strip()

        return json.loads(raw)

    except Exception as e:
        # Fallback to rule-based if Gemini fails for any reason
        return {
            "signal":     prescore["preliminary_signal"],
            "confidence": prescore["avg_rule_confidence"],
            "reasoning":  f"Gemini unavailable ({str(e)[:100]}) — using rule-based signal.",
            "risk_note":  "Verify Gemini API key and connectivity.",
        }

# ── Step 4: Main entry point ──────────────────────────────────────────────────

def analyze_market(ticker: str, period: str = "3mo") -> dict:
    """
    Full pipeline:
      1. Fetch data + compute indicators
      2. Rule-based pre-score
      3. Gemini AI interpretation
      4. Return unified result dict
    """
    indicators = compute_indicators(ticker, period)
    prescore   = rule_based_prescore(indicators)
    ai         = gemini_interpret(indicators, prescore)

    return {
        # Core fields the notebook expects
        "ticker":     ticker,
        "signal":     ai["signal"],
        "confidence": float(ai["confidence"]),
        "rsi":        indicators["rsi"],
        "close":      indicators["close"],

        # Extra AI + rule fields
        "reasoning":       ai.get("reasoning", ""),
        "risk_note":       ai.get("risk_note", ""),
        "rule_signal":     prescore["preliminary_signal"],
        "rule_confidence": prescore["avg_rule_confidence"],
    }

# ── Step 5: ADK LlmAgent wrapper ─────────────────────────────────────────────

market_agent = LlmAgent(
    name="market_analysis_agent",
    model="gemini-3.1-flash-lite",
    description="Analyzes technical indicators using quant rules + Gemini AI reasoning.",
    instruction="""You are a quantitative analyst. When asked about a stock:
    1. Call the analyze_market tool to get full technical + AI analysis.
    2. Summarise the signal, confidence, and reasoning clearly.
    3. Highlight any risk noted.""",
    tools=[analyze_market],
)