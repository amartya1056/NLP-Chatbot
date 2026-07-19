"""
app.py
──────
NexArch AI Chatbot — application entry point.

Run locally:
    pip install -r requirements.txt
    python app.py
Then open http://localhost:5000

The app uses an application-factory pattern so it can be imported by a
WSGI server (gunicorn) or run directly. On Replit it binds 0.0.0.0 and
reads the port from $PORT automatically.
"""

from datetime import timedelta

from flask import Flask

from config import config
from models import db
from routes.main_routes import main_bp
from routes.chat_routes import chat_bp


def create_app() -> Flask:
    app = Flask(__name__, static_folder="static", template_folder="templates")

    # --- Core config ---------------------------------------------------
    app.config["SECRET_KEY"] = config.SECRET_KEY
    app.config["JSON_SORT_KEYS"] = False
    # Keep the session (and therefore chat history) alive for 7 days.
    app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=7)

    # --- Database ------------------------------------------------------
    db.init_db()

    # --- Blueprints ----------------------------------------------------
    app.register_blueprint(main_bp)
    app.register_blueprint(chat_bp)

    # --- Error handlers ------------------------------------------------
    @app.errorhandler(404)
    def not_found(_e):
        return {"error": "Not found."}, 404

    @app.errorhandler(500)
    def server_error(_e):
        return {"error": "Something went wrong on our end."}, 500

    return app


# WSGI entry point (gunicorn app:app) and direct-run entry point.
app = create_app()


if __name__ == "__main__":
    print("─" * 60)
    print("  NexArch AI Chatbot")
    print(f"  → http://localhost:{config.PORT}")
    print("─" * 60)
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
