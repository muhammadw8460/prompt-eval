import os
from dotenv import load_dotenv

load_dotenv()

# ── Provider swap ─────────────────────────────────────────────────────────────
# Change this one line to switch backends; nothing else needs to change.
PROVIDER = "groq"  # "groq" | "anthropic" | "ollama"

# ── Groq (default — free tier, Llama 3) ──────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL   = "llama-3.3-70b-versatile"

# ── Anthropic (optional) ──────────────────────────────────────────────────────
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
ANTHROPIC_MODEL   = "claude-opus-4-8"

# ── Ollama (optional — local) ─────────────────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = "llama3"


def get_active_config() -> dict:
    if PROVIDER == "groq":
        return {"api_key": GROQ_API_KEY, "model": GROQ_MODEL}
    if PROVIDER == "anthropic":
        return {"api_key": ANTHROPIC_API_KEY, "model": ANTHROPIC_MODEL}
    if PROVIDER == "ollama":
        return {"base_url": OLLAMA_BASE_URL, "model": OLLAMA_MODEL}
    raise ValueError(f"Unknown provider: {PROVIDER!r}. Must be 'groq', 'anthropic', or 'ollama'.")
