"""
main.py
───────
Convenience entry point for hosts (like Replit) that default to running
`main.py`. It simply re-exports and launches the Flask app defined in
`app.py`, so `python main.py` and `python app.py` are equivalent.
"""

from app import app
from config import config

if __name__ == "__main__":
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
