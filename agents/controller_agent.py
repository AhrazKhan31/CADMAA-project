# agents/controller_agent.py
from google.adk.agents import LlmAgent


def synthesize_decisions(
    market_signal: str, market_confidence: float,
    sentiment_score: float, sentiment_confidence: float,
    risk_level: str, risk_confidence: float,
) -> dict:
    """
    Confidence-aware decision synthesis — the novel contribution of this system.
    Dynamically weights agent outputs by their confidence scores instead of fixed voting.

    Args:
        market_signal:        "BUY" | "SELL" | "HOLD"   ← from market_agent / analyze_market()
        market_confidence:    float 0.0–1.0
        sentiment_score:      float -1.0–1.0             ← from rag_agent / get_news_sentiment()["confidence"]
        sentiment_confidence: float 0.0–1.0              ← get_news_sentiment()["confidence"]
        risk_level:           "LOW" | "MEDIUM" | "HIGH"  ← from risk_agent / compute_risk_metrics()
        risk_confidence:      float 0.0–1.0

    Returns dict with: decision, composite_score, overall_confidence, weights,
                       sentiment_veto, explanation
    """
    # ── Guard: avoid division by zero if all confidences are 0 ────────────────
    total_conf = market_confidence + sentiment_confidence + risk_confidence
    if total_conf == 0.0:
        total_conf = 1.0

    # ── Normalize to get agent weights ────────────────────────────────────────
    w_market    = market_confidence    / total_conf
    w_sentiment = sentiment_confidence / total_conf
    w_risk      = risk_confidence      / total_conf

    # ── Convert categorical signals to numeric scores ─────────────────────────
    signal_map = {"BUY": 1.0, "HOLD": 0.0, "SELL": -1.0}
    # Risk is a modifier, not a directional vote:
    #   LOW risk   → slight boost  (+0.3)
    #   MEDIUM     → neutral       (0.0)
    #   HIGH risk  → penalty       (-0.3)
    risk_map = {"LOW": 0.3, "MEDIUM": 0.0, "HIGH": -0.3}

    market_score    = signal_map.get(market_signal, 0.0)
    sentiment_val   = float(sentiment_score)
    risk_adjustment = risk_map.get(risk_level, 0.0)

    # ── Weighted composite score ──────────────────────────────────────────────
    composite_score = (
        w_market    * market_score    +
        w_sentiment * sentiment_val   +
        w_risk      * risk_adjustment
    )

    # ── Sentiment veto ────────────────────────────────────────────────────────
    # If the RAG agent is highly confident AND the news strongly contradicts
    # the technical signal, force HOLD to avoid acting into bad news.
    sentiment_veto = (
        abs(sentiment_val) > 0.6
        and sentiment_confidence > 0.6
        and (
            (market_signal == "BUY"  and sentiment_val < -0.6) or
            (market_signal == "SELL" and sentiment_val >  0.6)
        )
    )

    if sentiment_veto:
        final    = "HOLD"
        veto_note = " [SENTIMENT VETO: strong news contradicts technical signal → HOLD]"
    elif composite_score > 0.1:
        final    = "BUY"
        veto_note = ""
    elif composite_score < -0.1:
        final    = "SELL"
        veto_note = ""
    else:
        final    = "HOLD"
        veto_note = ""

    overall_confidence = (market_confidence + sentiment_confidence + risk_confidence) / 3.0

    return {
        "decision":           final,
        "composite_score":    round(composite_score, 3),
        "overall_confidence": round(overall_confidence, 3),
        "weights": {
            "market":    round(w_market,    2),
            "sentiment": round(w_sentiment, 2),
            "risk":      round(w_risk,      2),
        },
        "sentiment_veto": sentiment_veto,
        "explanation": (
            f"Decision: {final}. "
            f"Market ({market_signal}, conf={market_confidence:.2f}) weighted at {w_market:.0%}. "
            f"Sentiment ({sentiment_val:+.2f}, conf={sentiment_confidence:.2f}) weighted at {w_sentiment:.0%}. "
            f"Risk ({risk_level}, conf={risk_confidence:.2f}) weighted at {w_risk:.0%}. "
            f"Composite score: {composite_score:.3f}.{veto_note}"
        ),
    }


def _load_sub_agents():
    """
    Lazy-load sub-agents to avoid circular imports at module load time.
    Called once when the LlmAgent is used via ADK runtime.
    For notebook use, import each agent directly — do NOT import controller_agent there.
    """
    from agents.market_agent import market_agent  # noqa: PLC0415
    from agents.rag_agent    import rag_agent     # noqa: PLC0415
    from agents.risk_agent   import risk_agent    # noqa: PLC0415
    return [market_agent, rag_agent, risk_agent]


# ── ADK LlmAgent ─────────────────────────────────────────────────────────────
# sub_agents is populated at runtime via _load_sub_agents().
# For notebook use: import analyze_market, get_news_sentiment, compute_risk_metrics,
# and synthesize_decisions directly — never import controller_agent in notebooks.

controller_agent = LlmAgent(
    name="confidence_aware_controller",
    model="gemini-3.1-flash-lite",
    description=(
        "Master orchestrator. Collects outputs from market, RAG/sentiment, and risk agents, "
        "then synthesizes a final trading decision using confidence-aware adaptive weighting."
    ),
    instruction="""You are the central decision controller for a multi-agent trading system.

Your workflow for every ticker:
1. Delegate to market_agent → get market_signal (BUY/SELL/HOLD) and market_confidence.
2. Delegate to rag_agent    → get sentiment_score (-1 to 1) and sentiment confidence.
3. Delegate to risk_agent   → get risk_level (LOW/MEDIUM/HIGH) and risk_confidence.
4. Call synthesize_decisions() with all six values to compute the confidence-weighted decision.
5. Present:
   - Final decision + composite score
   - Weight breakdown (which agent had most influence and why)
   - Whether a sentiment veto was triggered
   - The explanation string from the result

Always note which agent received the highest weight and explain why (because it had the highest confidence).""",
    tools=[synthesize_decisions],
    sub_agents=[],
)
def register_sub_agents():
    """
    Populate controller_agent.sub_agents at runtime.
    Call this ONCE from main.py or the ADK runner — never from notebooks.
    Safe to call multiple times (idempotent).

    Example usage in main.py:
        from agents.controller_agent import controller_agent, register_sub_agents
        register_sub_agents()
    """
    if controller_agent.sub_agents:
        return  # already registered, skip
    sub = _load_sub_agents()
    controller_agent.sub_agents = sub