"""
routes/main_routes.py
─────────────────────
Page routes: serves the single-page NexArch website (landing + chat).

Also owns the per-browser session id, stored in Flask's signed session
cookie, which scopes every conversation to the visitor who created it.
"""

from flask import Blueprint, render_template, session

from models import db
from models.nlp_engine import get_engine

main_bp = Blueprint("main", __name__)


def _ensure_session() -> str:
    """Return this browser's session id, creating one if needed."""
    if "sid" not in session:
        session["sid"] = db.new_session_id()
        session.permanent = True
    return session["sid"]


@main_bp.route("/")
def index():
    """The one page that is the whole app: NexArch site + AI assistant."""
    _ensure_session()
    company = get_engine().company
    return render_template("index.html", company=company)


@main_bp.route("/health")
def health():
    """Simple liveness probe (handy on Replit / uptime checks)."""
    return {"status": "ok", "service": "nexarch-chatbot"}
