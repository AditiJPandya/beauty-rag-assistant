"""All settings in one place. Secrets come from .env (never committed)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
# Model name is a setting, not a fact: change it in .env if Google renames it.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Gate for "I don't know": if the best passage's cosine similarity is below
# this, the question is treated as off-topic and Gemini is not called.
# 0.40 sits in the gap measured on 24 dev questions (in-scope min 0.547,
# off-topic max 0.294). Re-checked against the real eval set in Step 5.
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.40"))

TOP_K = 4  # passages shown to Gemini
REACTION_LOG = ROOT / "logs" / "reactions.jsonl"
