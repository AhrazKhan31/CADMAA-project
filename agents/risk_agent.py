# agents/risk_agent.py
from google.adk.agents import LlmAgent
import yfinance as yf
import numpy as np
import pandas as pd

def compute_risk_metrics(ticker: str) -> dict:
    """Compute VaR, volatility, and beta for risk assessment."""
    df = yf.download(ticker, period="6mo", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    # Then use df['Close'] instead of df['Close'] — it will now work reliably
    returns = df['Close'].pct_change().dropna()
    
    volatility = float(returns.std() * np.sqrt(252))
    var_95 = float(np.percentile(returns, 5))
    
    # Risk confidence: lower confidence when volatility is high
    risk_confidence = max(0.2, 1.0 - volatility)
    risk_level = "HIGH" if volatility > 0.4 else "MEDIUM" if volatility > 0.2 else "LOW"
    
    return {
        "ticker": ticker,
        "annualized_volatility": round(volatility, 4),
        "var_95": round(var_95, 4),
        "risk_level": risk_level,
        "confidence": round(risk_confidence, 4)
    }

risk_agent = LlmAgent(
    name="risk_assessment_agent",
    model="gemini-3.1-flash-lite",
    description="Assesses portfolio risk using VaR, volatility, and downside metrics.",
    instruction="""You are a risk management specialist.
    Compute risk metrics and classify risk as HIGH/MEDIUM/LOW.
    Always return a confidence score reflecting how reliable your assessment is.""",
    tools=[compute_risk_metrics]
)