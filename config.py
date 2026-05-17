# config.py
import os
from dotenv import load_dotenv

load_dotenv()

# ── Google Cloud ──────────────────────────────────────────────────────────────
GCP_PROJECT      = os.getenv("GOOGLE_CLOUD_PROJECT", "second-project-490706")
GCP_LOCATION     = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
GCP_BUCKET       = os.getenv("GCP_BUCKET", f"{GCP_PROJECT}-financial-data")

# ── Gemini / ADK ──────────────────────────────────────────────────────────────
GEMINI_MODEL     = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
USE_VERTEX_AI    = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "TRUE").upper() == "TRUE"

# ── Market Data ───────────────────────────────────────────────────────────────
DEFAULT_TICKERS  = ["AAPL", "MSFT", "GOOGL", "^SPX", "^CRSLDX", "RELIANCE.NS", "INFY.NS", "TCS.NS"]
DEFAULT_PERIOD   = "10y"
DEFAULT_INTERVAL = "1d"

# ── Agent Confidence Thresholds ───────────────────────────────────────────────
BUY_THRESHOLD    = 0.10
SELL_THRESHOLD   = -0.10
MIN_CONFIDENCE   = 0.30

# ── Risk Parameters ───────────────────────────────────────────────────────────
VAR_CONFIDENCE        = 0.95
RISK_FREE_RATE        = 0.069   # 6.9% Indian T-bill — use for Indian tickers (RELIANCE.NS etc.)
RISK_FREE_RATE_US     = 0.040   # 4.0% US T-bill    — use for US tickers (AAPL, MSFT, GOOGL)
HIGH_VOL_THRESH       = 0.40
MED_VOL_THRESH        = 0.20

# ── Backtesting ───────────────────────────────────────────────────────────────
BACKTEST_CASH    = 100_000
BACKTEST_FEES    = 0.001

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
DATA_RAW         = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED   = os.path.join(BASE_DIR, "data", "processed")
DATA_RESULTS     = os.path.join(BASE_DIR, "data", "results")

# ── API ───────────────────────────────────────────────────────────────────────
API_HOST         = os.getenv("API_HOST", "0.0.0.0")
API_PORT         = int(os.getenv("PORT", 8080))

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL        = os.getenv("LOG_LEVEL", "INFO")