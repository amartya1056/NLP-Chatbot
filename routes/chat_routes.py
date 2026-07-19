"""
routes/chat_routes.py
─────────────────────
JSON API powering the chat UI.

Endpoints (all under /api):
    POST /api/chat                      → send a message, get a bot reply
    GET  /api/conversations             → sidebar list for this session
    GET  /api/conversations/<id>        → full message history of a thread
    POST /api/conversations             → start a fresh conversation
    DELETE /api/conversations/<id>      → delete a conversation
    POST /api/conversations/<id>/clear  → clear messages but keep the thread
    GET  /api/stats                     → aggregate analytics (demo/README)

Every user↔bot exchange is persisted to SQLite (messages +
interaction_logs) with intent, confidence, sentiment and latency.
"""

import time

from flask import Blueprint, jsonify, request, session

from models import db
from models.nlp_engine import get_engine
from config import config

chat_bp = Blueprint("chat", __name__, url_prefix="/api")


def _sid() -> str:
    """Session id guard — mirrors main_routes._ensure_session()."""
    if "sid" not in session:
        session["sid"] = db.new_session_id()
        session.permanent = True
    return session["sid"]


def _title_from(text: str) -> str:
    """Derive a short sidebar title from the first user message."""
    text = " ".join(text.split())
    return (text[:40] + "…") if len(text) > 40 else (text or "New chat")


@chat_bp.post("/chat")
def chat():
    """Core endpoint: take a user message, return the assistant's reply."""
    sid = _sid()
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()
    conversation_id = data.get("conversation_id")

    if not message:
        return jsonify({"error": "Message cannot be empty."}), 400
    if len(message) > 2000:
        return jsonify({"error": "Message is too long (2000 char max)."}), 400

    # Find or create the conversation this message belongs to.
    conv = None
    if conversation_id:
        conv = db.get_conversation(int(conversation_id), sid)
    if conv is None:
        conversation_id = db.create_conversation(sid, title=_title_from(message))
        is_new = True
    else:
        conversation_id = conv["id"]
        is_new = False

    # Pull recent turns for conversational context/memory.
    history = db.get_recent_turns(conversation_id, config.CONTEXT_WINDOW)

    # Run the NLP pipeline (timed for the interaction log).
    engine = get_engine()
    started = time.perf_counter()
    result = engine.generate_response(message, history)
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    # Persist both sides of the exchange.
    db.add_message(conversation_id, "user", message, sentiment=result["sentiment"])
    db.add_message(
        conversation_id, "bot", result["reply"], intent=result["intent"]
    )
    db.log_interaction(
        conversation_id=conversation_id,
        user_message=message,
        bot_response=result["reply"],
        intent=result["intent"],
        confidence=result["confidence"],
        sentiment=result["sentiment"],
        source=result["source"],
        response_time_ms=elapsed_ms,
    )

    # First message → give the thread a real title.
    if is_new:
        db.rename_conversation(conversation_id, sid, _title_from(message))

    return jsonify(
        {
            "reply": result["reply"],
            "conversation_id": conversation_id,
            "meta": {
                "intent": result["intent"],
                "confidence": result["confidence"],
                "sentiment": result["sentiment"],
                "source": result["source"],
                "response_time_ms": elapsed_ms,
            },
            "is_new_conversation": is_new,
        }
    )


@chat_bp.get("/conversations")
def list_conversations():
    return jsonify({"conversations": db.get_conversations(_sid())})


@chat_bp.get("/conversations/<int:conversation_id>")
def get_conversation(conversation_id: int):
    sid = _sid()
    conv = db.get_conversation(conversation_id, sid)
    if conv is None:
        return jsonify({"error": "Conversation not found."}), 404
    conv["messages"] = db.get_messages(conversation_id)
    return jsonify(conv)


@chat_bp.post("/conversations")
def create_conversation():
    conversation_id = db.create_conversation(_sid())
    return jsonify({"conversation_id": conversation_id, "title": "New chat"}), 201


@chat_bp.delete("/conversations/<int:conversation_id>")
def delete_conversation(conversation_id: int):
    ok = db.delete_conversation(conversation_id, _sid())
    if not ok:
        return jsonify({"error": "Conversation not found."}), 404
    return jsonify({"deleted": conversation_id})


@chat_bp.post("/conversations/<int:conversation_id>/clear")
def clear_conversation(conversation_id: int):
    """Delete the messages but keep (and rename) the empty thread."""
    sid = _sid()
    if db.get_conversation(conversation_id, sid) is None:
        return jsonify({"error": "Conversation not found."}), 404
    # Reuse delete + recreate semantics via a fresh conversation.
    db.delete_conversation(conversation_id, sid)
    new_id = db.create_conversation(sid)
    return jsonify({"conversation_id": new_id})


@chat_bp.get("/stats")
def stats():
    return jsonify(db.get_stats())
