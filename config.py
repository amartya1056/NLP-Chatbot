"""
config.py
─────────
Central configuration for the NexArch AI Chatbot.

Values can be overridden with environment variables so the same code
runs locally, on Replit, or on any host without edits.
"""

import os

# Absolute path to the project root (this file's directory)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class Config:
    """Base configuration shared by every environment."""

    # --- Flask ---------------------------------------------------------
    SECRET_KEY = os.environ.get("SECRET_KEY", "nexarch-dev-secret-change-me")
    # Bind to 0.0.0.0 so Replit / containers expose the port publicly.
    HOST = os.environ.get("HOST", "0.0.0.0")
    PORT = int(os.environ.get("PORT", 5000))
    DEBUG = os.environ.get("FLASK_DEBUG", "1") == "1"

    # --- Database ------------------------------------------------------
    # SQLite file lives at the project root by default.
    DATABASE_PATH = os.environ.get(
        "DATABASE_PATH", os.path.join(BASE_DIR, "nexarch.db")
    )

    # --- NLP engine ----------------------------------------------------
    # Path to the NexArch knowledge base (FAQ / intents).
    KNOWLEDGE_BASE_PATH = os.path.join(BASE_DIR, "data", "knowledge_base.json")

    # Minimum cosine similarity for the TF-IDF intent matcher to "trust"
    # a knowledge-base answer. Below this we fall back to the neural
    # model (if available) or a generic fallback response.
    INTENT_CONFIDENCE_THRESHOLD = float(
        os.environ.get("INTENT_CONFIDENCE_THRESHOLD", 0.28)
    )

    # Toggle the Hugging Face neural fallback. Set to "0" to force the
    # app to stay lightweight (knowledge base + rules only), even if
    # transformers/torch happen to be installed.
    ENABLE_TRANSFORMERS = os.environ.get("ENABLE_TRANSFORMERS", "1") == "1"

    # Small, Replit-friendly conversational model. Only downloaded the
    # first time the neural fallback is actually triggered.
    TRANSFORMERS_MODEL = os.environ.get(
        "TRANSFORMERS_MODEL", "microsoft/DialoGPT-small"
    )

    # How many previous turns to feed back into the model / context.
    CONTEXT_WINDOW = int(os.environ.get("CONTEXT_WINDOW", 6))


# Convenience singleton used across the app.
config = Config()
