import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/hillstrom.csv.gz"
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports"
DB = PROCESSED / "campaign.duckdb"

# Any OpenAI-compatible endpoint works. The default is a free local model in Ollama.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")
