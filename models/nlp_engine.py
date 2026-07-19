"""
models/nlp_engine.py
────────────────────
The "brain" of the NexArch chatbot.

Pipeline for every incoming message:

    1. Preprocess with NLTK   → tokenize, lowercase, drop stopwords, lemmatize
    2. Sentiment with VADER   → positive / neutral / negative  (tunes tone)
    3. Intent match (TF-IDF)  → cosine-similarity vs. the knowledge base
         └─ if confident enough → return the on-brand KB answer
    4. Neural fallback        → Hugging Face conversational model (optional)
    5. Rule fallback          → friendly "I don't know that" response

Everything degrades gracefully: if NLTK data, scikit-learn, or the
transformers stack are missing, the engine still answers using whatever
is available. This keeps the app runnable on a fresh Replit in seconds.
"""

from __future__ import annotations

import json
import random
import re

from config import config


# ─────────────────────────────────────────────────────────────────────
# Optional / lazy imports. We never hard-crash if a heavy dep is absent.
# ─────────────────────────────────────────────────────────────────────
try:
    import nltk
    from nltk.stem import WordNetLemmatizer
    from nltk.sentiment import SentimentIntensityAnalyzer

    _NLTK_AVAILABLE = True
except Exception:  # pragma: no cover - only if nltk isn't installed
    _NLTK_AVAILABLE = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    _SKLEARN_AVAILABLE = True
except Exception:  # pragma: no cover
    _SKLEARN_AVAILABLE = False


def _ensure_nltk_data() -> None:
    """Download the small NLTK corpora we rely on, once, quietly."""
    if not _NLTK_AVAILABLE:
        return
    required = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("corpora/stopwords", "stopwords"),
        ("sentiment/vader_lexicon", "vader_lexicon"),
    ]
    for path, pkg in required:
        try:
            nltk.data.find(path)
        except Exception:
            # LookupError when missing; some resources (e.g. punkt_tab)
            # can raise OSError during path resolution. Either way, try
            # to fetch the package — and never let setup crash the app.
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass  # offline? we'll fall back to regex tokenizing.


class NLPEngine:
    """Encapsulates all natural-language understanding for the bot."""

    # Generic conversational "filler" words that carry no meaning in our
    # knowledge base. Dropping them stops a single high-IDF word like
    # "tell" from making an off-topic query ("tell me a joke") falsely
    # match an intent ("tell me about NexArch").
    FILLER_WORDS = {
        "tell", "give", "show", "please", "kindly", "wanna", "gonna",
        "hey", "okay", "ok", "well", "just", "really", "actually",
    }

    def __init__(self) -> None:
        self.company: dict = {}
        self.intents: list[dict] = []
        self.fallbacks: list[str] = []

        # TF-IDF artifacts (built once at load).
        self._vectorizer = None
        self._pattern_matrix = None
        self._pattern_tags: list[str] = []

        # NLTK helpers.
        self._lemmatizer = None
        self._sentiment = None
        self._stopwords: set[str] = set()

        # Lazy neural model handles.
        self._hf_pipeline = None
        self._hf_tried = False

        self._load_knowledge_base()
        self._init_nltk()
        self._build_intent_index()

    # ── Setup ─────────────────────────────────────────────────────────
    def _load_knowledge_base(self) -> None:
        with open(config.KNOWLEDGE_BASE_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        self.company = data.get("company", {})
        self.intents = data.get("intents", [])
        self.fallbacks = data.get("fallbacks", ["Sorry, I didn't understand that."])

    def _init_nltk(self) -> None:
        if not _NLTK_AVAILABLE:
            return
        _ensure_nltk_data()
        try:
            self._lemmatizer = WordNetLemmatizer()
        except Exception:
            self._lemmatizer = None
        try:
            self._sentiment = SentimentIntensityAnalyzer()
        except Exception:
            self._sentiment = None
        try:
            from nltk.corpus import stopwords

            self._stopwords = set(stopwords.words("english"))
        except Exception:
            self._stopwords = set()
        # Always drop the curated filler words, even if NLTK's stopword
        # corpus failed to load (offline fallback).
        self._stopwords |= self.FILLER_WORDS

    def _build_intent_index(self) -> None:
        """Flatten every pattern into a TF-IDF matrix for fast matching."""
        patterns, tags = [], []
        for intent in self.intents:
            for pattern in intent.get("patterns", []):
                patterns.append(self.preprocess(pattern))
                tags.append(intent["tag"])
        self._pattern_tags = tags

        if _SKLEARN_AVAILABLE and patterns:
            self._vectorizer = TfidfVectorizer(ngram_range=(1, 2))
            self._pattern_matrix = self._vectorizer.fit_transform(patterns)

    # ── Text preprocessing ────────────────────────────────────────────
    def preprocess(self, text: str) -> str:
        """Lowercase, strip punctuation, drop stopwords, lemmatize."""
        text = text.lower().strip()
        text = re.sub(r"[^a-z0-9\s']", " ", text)

        if _NLTK_AVAILABLE:
            try:
                tokens = nltk.word_tokenize(text)
            except Exception:
                tokens = text.split()
        else:
            tokens = text.split()

        cleaned = []
        for tok in tokens:
            if tok in self._stopwords:
                continue
            if self._lemmatizer is not None:
                try:
                    tok = self._lemmatizer.lemmatize(tok)
                except Exception:
                    pass
            cleaned.append(tok)

        # If stopword removal nuked everything (e.g. "how are you"),
        # fall back to the raw tokens so short queries still match.
        return " ".join(cleaned) if cleaned else " ".join(tokens)

    def analyze_sentiment(self, text: str) -> str:
        """Return 'positive' | 'neutral' | 'negative'."""
        if self._sentiment is None:
            return "neutral"
        score = self._sentiment.polarity_scores(text)["compound"]
        if score >= 0.35:
            return "positive"
        if score <= -0.35:
            return "negative"
        return "neutral"

    # ── Intent matching ───────────────────────────────────────────────
    def match_intent(self, text: str) -> tuple[str | None, float]:
        """
        Return (tag, confidence) for the best-matching intent using
        TF-IDF cosine similarity. Falls back to keyword overlap when
        scikit-learn is unavailable.
        """
        processed = self.preprocess(text)

        if self._vectorizer is not None and self._pattern_matrix is not None:
            vec = self._vectorizer.transform([processed])
            sims = cosine_similarity(vec, self._pattern_matrix)[0]
            best_idx = int(sims.argmax())
            return self._pattern_tags[best_idx], float(sims[best_idx])

        return self._keyword_match(processed)

    def _keyword_match(self, processed: str) -> tuple[str | None, float]:
        """Lightweight Jaccard-style fallback when scikit-learn is absent."""
        query_words = set(processed.split())
        if not query_words:
            return None, 0.0
        best_tag, best_score = None, 0.0
        for intent in self.intents:
            for pattern in intent.get("patterns", []):
                pat_words = set(self.preprocess(pattern).split())
                if not pat_words:
                    continue
                overlap = len(query_words & pat_words)
                score = overlap / len(query_words | pat_words)
                if score > best_score:
                    best_score, best_tag = score, intent["tag"]
        return best_tag, best_score

    def _response_for_tag(self, tag: str) -> str | None:
        for intent in self.intents:
            if intent["tag"] == tag:
                return random.choice(intent["responses"])
        return None

    # ── Neural fallback (optional) ────────────────────────────────────
    def _get_hf_pipeline(self):
        """Lazily load a small Hugging Face conversational model."""
        if self._hf_tried:
            return self._hf_pipeline
        self._hf_tried = True

        if not config.ENABLE_TRANSFORMERS:
            return None
        try:
            from transformers import pipeline

            self._hf_pipeline = pipeline(
                "text-generation",
                model=config.TRANSFORMERS_MODEL,
            )
        except Exception:
            # transformers/torch missing or model download failed —
            # totally fine, we just skip the neural brain.
            self._hf_pipeline = None
        return self._hf_pipeline

    def _neural_reply(self, text: str, history: list[dict]) -> str | None:
        pipe = self._get_hf_pipeline()
        if pipe is None:
            return None
        try:
            # Build a short dialogue context from recent turns.
            context = ""
            for turn in history[-config.CONTEXT_WINDOW:]:
                context += turn["content"].strip() + pipe.tokenizer.eos_token
            context += text + pipe.tokenizer.eos_token

            out = pipe(
                context,
                max_new_tokens=60,
                pad_token_id=pipe.tokenizer.eos_token_id,
                do_sample=True,
                top_p=0.9,
                temperature=0.8,
            )
            generated = out[0]["generated_text"][len(context):].strip()
            generated = generated.split(pipe.tokenizer.eos_token)[0].strip()
            return generated or None
        except Exception:
            return None

    # ── Public API ────────────────────────────────────────────────────
    def generate_response(
        self, text: str, history: list[dict] | None = None
    ) -> dict:
        """
        Main entry point. Returns a dict with the reply plus rich metadata
        (intent, confidence, sentiment, source) that the caller logs.
        """
        history = history or []
        text = (text or "").strip()

        if not text:
            return {
                "reply": "Did you mean to send a message? Ask me anything about NexArch! 🙂",
                "intent": "empty",
                "confidence": 1.0,
                "sentiment": "neutral",
                "source": "rule",
            }

        sentiment = self.analyze_sentiment(text)
        tag, confidence = self.match_intent(text)

        # 1) Confident knowledge-base match → on-brand answer.
        if tag and confidence >= config.INTENT_CONFIDENCE_THRESHOLD:
            reply = self._response_for_tag(tag)
            if reply:
                return {
                    "reply": reply,
                    "intent": tag,
                    "confidence": round(confidence, 3),
                    "sentiment": sentiment,
                    "source": "knowledge_base",
                }

        # 2) Neural fallback for open-ended chat (if enabled/available).
        neural = self._neural_reply(text, history)
        if neural:
            return {
                "reply": neural,
                "intent": tag or "open_conversation",
                "confidence": round(confidence, 3),
                "sentiment": sentiment,
                "source": "neural",
            }

        # 3) Graceful rule-based fallback.
        reply = random.choice(self.fallbacks)
        # A little empathy if the user sounds frustrated.
        if sentiment == "negative":
            reply = "I'm sorry if something's been frustrating. " + reply
        return {
            # Logged as "fallback": the best tag was below the confidence
            # threshold, so it isn't a real intent match.
            "reply": reply,
            "intent": "fallback",
            "confidence": round(confidence, 3),
            "sentiment": sentiment,
            "source": "fallback",
        }


# Build a single shared engine at import time. The first request pays the
# (small) NLTK setup cost; the neural model, if any, loads lazily later.
_engine: NLPEngine | None = None


def get_engine() -> NLPEngine:
    global _engine
    if _engine is None:
        _engine = NLPEngine()
    return _engine
