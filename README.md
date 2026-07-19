<div align="center">

# 🤖 NexArch — AI-Powered Chatbot

### A clean, modern, full-stack NLP chatbot with a ChatGPT-style interface

*Meet **Nova** — the on-site AI assistant for **NexArch**, a (fictional) AI software-architecture platform.*

**Python · Flask · NLTK · scikit-learn · Hugging Face Transformers · SQLite · Vanilla JS**

</div>

---

## 📑 Table of Contents

1. [Overview](#-overview)
2. [Screenshots & UI](#-screenshots--ui)
3. [Features](#-features)
4. [Architecture](#-architecture)
5. [The NLP Pipeline (deep dive)](#-the-nlp-pipeline-deep-dive)
6. [Tech Stack](#-tech-stack)
7. [Project Structure](#-project-structure)
8. [Prerequisites](#-prerequisites)
9. [Installation & Setup](#-installation--setup)
10. [Running the App](#-running-the-app)
11. [Lightweight vs. Full Mode](#-lightweight-vs-full-mode)
12. [Configuration](#-configuration)
13. [Usage Guide](#-usage-guide)
14. [API Reference](#-api-reference)
15. [Database Schema](#-database-schema)
16. [Customizing Nova](#-customizing-nova)
17. [Deployment](#-deployment)
18. [Troubleshooting](#-troubleshooting)
19. [Performance Notes](#-performance-notes)
20. [Roadmap / Extension Ideas](#-roadmap--extension-ideas)
21. [FAQ](#-faq)
22. [License](#-license)

---

## 🧭 Overview

**NexArch** is a portfolio-quality, full-stack **AI chatbot** built to look and feel
like the built-in assistant of a real SaaS product. The (fictional) company
*NexArch* makes an AI software-architecture platform, and **Nova** is its friendly
on-site assistant, answering questions about **features, pricing, integrations,
security, and onboarding** through a polished, ChatGPT-style chat interface.

Under the hood it's a genuine natural-language-processing application:

- **NLTK** cleans and normalizes every message.
- **VADER** reads the user's sentiment to tune Nova's tone.
- A **TF-IDF + cosine-similarity** intent matcher maps messages to on-brand answers.
- An **optional Hugging Face Transformers** model handles open-ended chat.
- **SQLite** persists every conversation and a full interaction log.

The design goal: make the bot feel **smart, responsive, and professional** — while
remaining lightweight enough to run on a fresh Replit or laptop in seconds.

> **Why "hybrid"?** Pure LLM chatbots hallucinate product facts; pure rule bots feel
> robotic. NexArch combines a **knowledge base** (accurate, on-brand answers) with a
> **neural fallback** (natural, open-ended chat) and **graceful rule fallbacks**
> (never crashes, always helpful).

---

## 🖼 Screenshots & UI

The interface is a **clean, professional light theme** — white panels, soft shadows,
and a subtle purple→blue brand gradient. Layout:

```
┌──────────────┬────────────────────────────────────────────────┐
│  NexArch     │  ● New chat                        Clear  [Start]│  ← top bar
│  Nova        │                                                  │
│              │                  ◇ NexArch logo                  │
│ [+ New chat] │              Hi, I'm Nova 👋                     │
│              │   Design, visualize & ship resilient…            │
│ ┌──────────┐ │                                                  │
│ │ Pricing… │ │   ┌────────────┐ ┌────────────┐                 │
│ │ GitHub…  │ │   │🚀 What is  │ │💰 How much  │  ← suggestions  │
│ │ Getting… │ │   │  NexArch?  │ │  is Pro?    │                 │
│ └──────────┘ │   └────────────┘ └────────────┘                 │
│              │                                                  │
│              │                    How much is Pro?  ┌─────────┐ │  ← user (right)
│              │                                      │ gradient│ │
│              │  ┌──────────────────────────┐        └─────────┘ │
│  NexArch     │  │ N  NexArch has 3 plans…   │  ← bot (left)      │
│  Cloud ●     │  │    [Knowledge base] [1ms] │                    │
│              │  └──────────────────────────┘                    │
│              │  ┌────────────────────────────────────────────┐  │
│              │  │  Message Nova…                        [ ➤ ] │  │  ← composer
│              │  └────────────────────────────────────────────┘  │
└──────────────┴────────────────────────────────────────────────┘
   sidebar                        chat panel
```

**Key UI details**
- User messages appear on the **right** in a gradient bubble; Nova's on the **left**
  in a white bubble with a subtle border.
- Each bot reply shows small **badges**: the answer **source** (`Knowledge base` /
  `Neural model` / `Fallback`) and the **response time** in ms.
- A **typing indicator** (bouncing dots) shows while Nova is "thinking."
- The **sidebar** lists past conversations; click to reopen, hover to delete.
- Fully **responsive** — the sidebar collapses into a slide-in drawer on mobile.

> 💡 To add real screenshots to this README, drop images into `docs/screenshots/`
> and reference them, e.g. `![Chat](docs/screenshots/chat.png)`.

---

## ✨ Features

| Category | What you get |
|---|---|
| 💬 **ChatGPT-style UI** | Message bubbles (you right, Nova left), typing indicator, auto-growing composer, one-click suggestion chips |
| 🧠 **Real NLP pipeline** | NLTK preprocessing → VADER sentiment → TF-IDF intent matching → optional neural fallback |
| 🧵 **Contextual memory** | The last *N* turns are fed back into the engine so replies stay on-topic within a session |
| 🗂️ **Conversation history** | Every chat is saved and listed in the sidebar; reopen or delete any thread |
| 🗄️ **SQLite logging** | Full interaction logs: message, reply, intent, confidence, sentiment, source, latency |
| ♻️ **New / Clear chat** | Start a fresh conversation or clear the current one in one click |
| 😊 **Sentiment-aware tone** | If a user sounds frustrated, Nova responds with extra empathy |
| 🛟 **Graceful fallbacks** | Friendly, helpful responses for anything outside the knowledge base |
| 📊 **Live analytics** | A `/api/stats` endpoint (surfaced in the sidebar) tracks interactions, avg latency, and top intents |
| 📱 **Responsive design** | Works beautifully on desktop and mobile |
| ⚡ **Runs anywhere** | Zero external CDNs; heavy ML deps are optional and load lazily |
| 🔒 **Session isolation** | Conversations are scoped to a signed session cookie |

---

## 🏗 Architecture

```
                         ┌─────────────────────────────┐
                         │          Browser            │
                         │  index.html · styles.css    │
                         │        chat.js (fetch)      │
                         └───────────────┬─────────────┘
                                         │  JSON over HTTP
                                         ▼
        ┌──────────────────────────────────────────────────────────┐
        │                     Flask app (app.py)                     │
        │                                                            │
        │   routes/main_routes.py         routes/chat_routes.py      │
        │   • GET  /                      • POST   /api/chat         │
        │   • GET  /health                • GET    /api/conversations│
        │                                 • GET/DELETE /…/<id>       │
        │                                 • GET    /api/stats        │
        └───────────────┬───────────────────────────┬──────────────┘
                        │                           │
                        ▼                           ▼
        ┌───────────────────────────┐   ┌──────────────────────────┐
        │   models/nlp_engine.py    │   │       models/db.py       │
        │  (NLTK · sklearn · HF)    │   │        (SQLite)          │
        │                           │   │  conversations           │
        │  knowledge_base.json ─────┤   │  messages                │
        │                           │   │  interaction_logs        │
        └───────────────────────────┘   └──────────────────────────┘
```

**Request lifecycle for a chat message**

1. `chat.js` sends `POST /api/chat` with the message + current `conversation_id`.
2. `chat_routes.py` resolves (or creates) the conversation, then pulls the recent
   turns from SQLite for **context**.
3. `nlp_engine.generate_response()` runs the full NLP pipeline (see below).
4. Both messages + a rich **interaction log** are written to SQLite.
5. The reply and metadata (`intent`, `confidence`, `sentiment`, `source`,
   `response_time_ms`) return as JSON and render in the UI.

---

## 🧠 The NLP Pipeline (deep dive)

Every message flows through a layered pipeline in
[`models/nlp_engine.py`](models/nlp_engine.py):

```
user message
    │
    ▼
1. PREPROCESS (NLTK)
     • lowercase + strip punctuation
     • tokenize (punkt)
     • drop stopwords + curated FILLER_WORDS  ("tell", "show", "please", …)
     • lemmatize (WordNet)
    │
    ▼
2. SENTIMENT (VADER)  →  positive / neutral / negative   (tunes Nova's tone)
    │
    ▼
3. INTENT MATCH (scikit-learn TF-IDF, 1–2 grams)
     • cosine similarity of the message vs. every knowledge-base pattern
     • best tag + confidence score
        │
        ├─ confidence ≥ THRESHOLD (0.28)  →  return the on-brand KB answer ✅
        │
        ▼ (not confident enough)
4. NEURAL FALLBACK (Hugging Face, optional)
     • DialoGPT-small, lazy-loaded on first use
     • uses recent turns as dialogue context
        │
        ▼ (unavailable / disabled)
5. RULE FALLBACK
     • friendly "let me point you to support" reply
     • adds empathy if sentiment is negative
```

**Why the `FILLER_WORDS` set matters.** Generic words like *tell*, *show*, or
*please* carry no product meaning but can dominate a TF-IDF match. Without filtering,
*"tell me a joke"* would falsely match *"tell me about NexArch."* Dropping these
words cleanly separates real questions (which score **≥ 0.28**) from off-topic ones
(which drop to **0.0** and hit the friendly fallback).

**Graceful degradation.** Every stage is defensive: if NLTK data, scikit-learn, or
the transformers stack is missing, the engine automatically falls back to whatever is
available (down to regex tokenizing + keyword overlap). **The app never crashes on a
missing dependency.**

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| **Language** | Python 3.9+ |
| **Web framework** | Flask 3 (application-factory pattern, blueprints) |
| **NLP — classic** | NLTK (punkt tokenizer, WordNet lemmatizer, stopwords, VADER sentiment) |
| **NLP — vectorization** | scikit-learn (`TfidfVectorizer`, `cosine_similarity`) |
| **NLP — neural (optional)** | Hugging Face Transformers + PyTorch (`microsoft/DialoGPT-small`) |
| **Database** | SQLite (standard-library `sqlite3`) |
| **Frontend** | Semantic HTML, a custom self-contained CSS design system, vanilla JS (Fetch API) |
| **Config** | Environment variables via `config.py` |

> **No frontend build step, no npm, no CDNs.** The UI is intentionally dependency-free
> so it loads instantly and works offline.

---

## 📁 Project Structure

```
NexArch/
├── app.py                    # Flask app factory + entry point
├── main.py                   # Alternate entry point (hosts that run main.py)
├── config.py                 # Env-driven configuration (single source of truth)
├── requirements.txt          # Python dependencies
├── README.md                 # You are here
├── .replit                   # Replit run/deploy configuration
├── .gitignore
│
├── data/
│   └── knowledge_base.json   # Nova's brain: company info, 15 intents, fallbacks
│
├── models/
│   ├── __init__.py
│   ├── db.py                 # SQLite data layer (conversations · messages · logs)
│   └── nlp_engine.py         # The NLP engine (NLTK · TF-IDF · Transformers)
│
├── routes/
│   ├── __init__.py
│   ├── main_routes.py        # Page + session routes  (/, /health)
│   └── chat_routes.py        # JSON chat API           (/api/*)
│
├── templates/
│   ├── base.html             # HTML skeleton (favicon, meta, CSS/JS includes)
│   └── index.html            # The single-page app: NexArch site + chat
│
└── static/
    ├── css/
    │   └── styles.css        # Professional light-theme design system
    └── js/
        └── chat.js           # Front-end controller (chat, sidebar, typing…)
```

---

## ✅ Prerequisites

- **Python 3.9 or newer** (developed & tested on 3.11)
- **pip** (bundled with Python)
- **~200 MB free disk** *if* you enable the optional neural fallback (PyTorch)
- An internet connection on **first run** (NLTK downloads a few small corpora once)

Check your Python:

```bash
python --version    # should print 3.9+ (on some systems use python3)
```

---

## 🚀 Installation & Setup

### 1. Get the code

Place the project somewhere convenient, then open a terminal in its folder.

### 2. Create a virtual environment (recommended)

<details open>
<summary><strong>Windows (PowerShell)</strong></summary>

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
</details>

<details>
<summary><strong>Windows (cmd.exe)</strong></summary>

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```
</details>

<details>
<summary><strong>macOS / Linux</strong></summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
```
</details>

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> ⏳ This installs PyTorch + Transformers (the neural fallback), which is a large
> download. For a **fast, lightweight install**, see
> [Lightweight vs. Full Mode](#-lightweight-vs-full-mode).

### 4. (Optional) Pre-download NLTK data

The app downloads NLTK corpora automatically on first run, but you can do it upfront:

```bash
python -c "import nltk; [nltk.download(p) for p in ['punkt','punkt_tab','wordnet','omw-1.4','stopwords','vader_lexicon']]"
```

---

## ▶️ Running the App

```bash
python app.py
```

You'll see:

```
────────────────────────────────────────────────────────────
  NexArch AI Chatbot
  → http://localhost:5000
────────────────────────────────────────────────────────────
```

Open **http://localhost:5000** in your browser and start chatting with Nova. 🎉

> **Port already in use?** Some machines run another service on port 5000. Just pick
> a different port (see [Configuration](#-configuration) and
> [Troubleshooting](#-troubleshooting)):
>
> ```bash
> # Windows PowerShell
> $env:PORT="8000"; python app.py
> # macOS/Linux
> PORT=8000 python app.py
> ```

---

## 🪶 Lightweight vs. Full Mode

The `transformers` + `torch` packages power the **neural fallback** only. The chatbot
is fully functional without them (knowledge base + rules).

### Lightweight mode (recommended for Replit / quick demos)

Install only the small, fast dependencies:

```bash
pip install Flask nltk scikit-learn numpy
python app.py
```

Or comment out `transformers` and `torch` in `requirements.txt` before installing.

To force lightweight behaviour even when the packages *are* installed:

```bash
# Windows PowerShell
$env:ENABLE_TRANSFORMERS="0"; python app.py
# macOS/Linux
ENABLE_TRANSFORMERS=0 python app.py
```

### Full mode

Install everything from `requirements.txt`. The first time an out-of-knowledge-base
question triggers the neural fallback, the model (~350 MB) downloads and caches.

| | Lightweight | Full |
|---|---|---|
| Install size | ~50 MB | ~2 GB (with PyTorch) |
| Cold start | Instant | Instant (model loads lazily) |
| Product Q&A | ✅ Excellent | ✅ Excellent |
| Open-ended chat | Friendly fallback | Neural responses |
| Best for | Replit, demos, portfolios | Local experimentation |

---

## ⚙️ Configuration

All settings live in [`config.py`](config.py) and can be overridden with environment
variables — no code edits required.

| Variable | Default | Description |
|---|---|---|
| `PORT` | `5000` | Web server port |
| `HOST` | `0.0.0.0` | Bind address (0.0.0.0 exposes it on your network / Replit) |
| `FLASK_DEBUG` | `1` | `1` = debug + auto-reload, `0` = off |
| `SECRET_KEY` | dev value | Flask session-signing key — **set a real secret in production** |
| `DATABASE_PATH` | `./nexarch.db` | SQLite database file location |
| `INTENT_CONFIDENCE_THRESHOLD` | `0.28` | Minimum cosine similarity to trust a knowledge-base answer |
| `ENABLE_TRANSFORMERS` | `1` | Toggle the neural fallback (`0` = knowledge base + rules only) |
| `TRANSFORMERS_MODEL` | `microsoft/DialoGPT-small` | Hugging Face model id for the fallback |
| `CONTEXT_WINDOW` | `6` | Number of previous turns kept as conversation context |

**Example — a production-ish launch:**

```bash
SECRET_KEY="a-long-random-string" ENABLE_TRANSFORMERS=0 PORT=8000 FLASK_DEBUG=0 python app.py
```

---

## 📖 Usage Guide

1. **Start a conversation** — type in the composer and press **Enter** (Shift+Enter
   for a newline), or click a **suggestion chip** to send a starter question.
2. **Watch Nova think** — a typing indicator appears while the reply is generated.
3. **Read the badges** — every answer is tagged with its **source** and **latency**.
4. **Browse history** — past conversations appear in the left sidebar; click any to
   reopen it, or hover and click the trash icon to delete it.
5. **New chat** — click **+ New chat** (sidebar) to start fresh.
6. **Clear** — click **Clear** (top bar) to wipe the current thread and start over.

**Things to ask Nova:**
- *"What is NexArch?"*
- *"How much does the Pro plan cost?"*
- *"Does it integrate with GitHub and Slack?"*
- *"Is my data secure?"*
- *"How do I get started?"*
- *"Can I book a demo?"*
- *"What can you do?"*

---

## 🔌 API Reference

Base URL: `http://localhost:5000`
All endpoints send/receive JSON. Session state is held in a signed cookie, so use a
cookie jar when calling from `curl`.

### `POST /api/chat`

Send a message and receive Nova's reply.

**Request body**

```json
{
  "message": "How much does the Pro plan cost?",
  "conversation_id": 12          // optional; omit to start a new conversation
}
```

**Response `200`**

```json
{
  "reply": "NexArch has three plans:\n\n• Starter — Free forever…",
  "conversation_id": 12,
  "is_new_conversation": false,
  "meta": {
    "intent": "pricing",
    "confidence": 0.612,
    "sentiment": "neutral",
    "source": "knowledge_base",
    "response_time_ms": 2
  }
}
```

**Errors:** `400` if the message is empty or exceeds 2000 characters.

---

### `GET /api/conversations`

List the current session's conversations (most recently updated first).

```json
{
  "conversations": [
    {
      "id": 12,
      "title": "How much does the Pro plan cost?",
      "message_count": 4,
      "created_at": "2026-07-19T10:00:00+00:00",
      "updated_at": "2026-07-19T10:03:00+00:00"
    }
  ]
}
```

### `GET /api/conversations/<id>`

Fetch a single conversation with its full message history.

```json
{
  "id": 12,
  "title": "How much does the Pro plan cost?",
  "created_at": "…",
  "updated_at": "…",
  "messages": [
    { "role": "user", "content": "How much…", "intent": null, "sentiment": "neutral", "created_at": "…" },
    { "role": "bot",  "content": "NexArch has…", "intent": "pricing", "sentiment": null, "created_at": "…" }
  ]
}
```

### `POST /api/conversations`

Create a new (empty) conversation. Returns `{ "conversation_id": 13, "title": "New chat" }`.

### `DELETE /api/conversations/<id>`

Delete a conversation and all of its messages/logs. Returns `{ "deleted": 13 }`.

### `POST /api/conversations/<id>/clear`

Clear the current thread (deletes its messages and returns a fresh conversation id).

### `GET /api/stats`

Aggregate analytics across the database.

```json
{
  "conversations": 8,
  "messages": 42,
  "interactions_logged": 21,
  "avg_response_ms": 1.7,
  "top_intents": [
    { "intent": "pricing", "n": 6 },
    { "intent": "integrations", "n": 4 }
  ]
}
```

### `GET /health`

Liveness probe → `{ "status": "ok", "service": "nexarch-chatbot" }`.

---

### Example calls

**cURL**

```bash
curl -c jar.txt -b jar.txt -X POST http://localhost:5000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Does it work with GitHub?"}'
```

**Python**

```python
import requests

s = requests.Session()                       # keeps the session cookie
r = s.post("http://localhost:5000/api/chat",
           json={"message": "How do I get started?"})
data = r.json()
print(data["reply"])
print(data["meta"])                          # intent, confidence, sentiment, source, latency
```

---

## 🗄 Database Schema

SQLite, created automatically on first run at `DATABASE_PATH` (default `./nexarch.db`).

```sql
-- One row per chat thread (session-scoped)
CREATE TABLE conversations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT    NOT NULL,
    title       TEXT    NOT NULL DEFAULT 'New chat',
    created_at  TEXT    NOT NULL,
    updated_at  TEXT    NOT NULL
);

-- Every user/bot message
CREATE TABLE messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL,
    role            TEXT    NOT NULL,     -- 'user' | 'bot'
    content         TEXT    NOT NULL,
    intent          TEXT,
    sentiment       TEXT,
    created_at      TEXT    NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations (id)
);

-- Analytics record for each exchange
CREATE TABLE interaction_logs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id  INTEGER NOT NULL,
    user_message     TEXT    NOT NULL,
    bot_response     TEXT    NOT NULL,
    intent           TEXT,
    confidence       REAL,
    sentiment        TEXT,
    source           TEXT,                -- 'knowledge_base' | 'neural' | 'fallback' | 'rule'
    response_time_ms INTEGER,
    created_at       TEXT    NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations (id)
);
```

**Inspect it anytime** (needs the `sqlite3` CLI):

```bash
sqlite3 nexarch.db ".tables"
sqlite3 nexarch.db "SELECT intent, COUNT(*) FROM interaction_logs GROUP BY intent ORDER BY 2 DESC;"
sqlite3 nexarch.db "SELECT AVG(response_time_ms) FROM interaction_logs;"
```

---

## 🎨 Customizing Nova

Nova's entire personality and knowledge live in
[`data/knowledge_base.json`](data/knowledge_base.json) — **no code changes needed** to
retarget the bot to your own product.

```jsonc
{
  "company": {
    "name": "NexArch",
    "assistant_name": "Nova",
    "tagline": "Design, visualize, and ship resilient system architecture with AI."
  },
  "intents": [
    {
      "tag": "pricing",
      "patterns": ["how much does it cost", "pricing", "plans", "price", "…"],
      "responses": ["NexArch has three plans: …"]
    }
    // …add / edit intents here
  ],
  "fallbacks": ["That's a great question — I'm best with questions about …"]
}
```

- **`patterns`** — example ways a user might phrase the intent (drives TF-IDF matching).
  More varied patterns → better matching.
- **`responses`** — one is chosen at random. Supports `**bold**`, URLs, and emails
  (auto-linked in the UI), and `\n` for line breaks.
- The TF-IDF index **rebuilds automatically** on restart.

**Tuning tips**
- Answers not matching? Add more `patterns` or lower `INTENT_CONFIDENCE_THRESHOLD`.
- Too many false matches? Raise the threshold or add words to `FILLER_WORDS` in
  [`models/nlp_engine.py`](models/nlp_engine.py).

---

## ☁️ Deployment

### Replit

1. Create a new Repl and import/upload this project.
2. Replit reads [`.replit`](.replit) and runs `python app.py` on **Run**.
3. If needed, run `pip install -r requirements.txt` in the Shell first.
4. **Tip:** use [lightweight mode](#-lightweight-vs-full-mode) on Replit to avoid the
   large PyTorch download.

### Production (any host)

The Flask dev server is fine for demos but **not for production**. Use a WSGI server:

```bash
pip install gunicorn
gunicorn app:app --bind 0.0.0.0:8000 --workers 2
```

Production checklist:
- Set a strong `SECRET_KEY`.
- Set `FLASK_DEBUG=0`.
- Put it behind a reverse proxy (nginx) with HTTPS.
- Consider a persistent volume for `nexarch.db` (or migrate to Postgres).

---

## 🧯 Troubleshooting

| Symptom | Cause & fix |
|---|---|
| **Routes 404 / wrong responses on port 5000** | Another app already owns port 5000 on your machine. Run on another port: `PORT=8000 python app.py`, and confirm with `curl http://localhost:8000/health`. |
| **`NLTK ... Resource not found`** | First-run download was interrupted. Re-run the pre-download command in [Setup step 4](#-installation--setup). Requires internet. |
| **First message is slow** | NLTK data downloads on first use (once), and in full mode the neural model loads lazily on the first fallback. Subsequent messages are fast. |
| **`transformers` / `torch` install is huge or fails** | Use [lightweight mode](#-lightweight-vs-full-mode) — the app works great without them. |
| **Emoji look garbled in a terminal** | Cosmetic Windows console encoding only; the web UI renders emoji correctly. |
| **Sidebar history is empty after restart** | History is tied to the session cookie. Clearing cookies or using a different browser starts a fresh session. Data still lives in `nexarch.db`. |
| **Port/permission errors on `0.0.0.0`** | Bind locally instead: `HOST=127.0.0.1 python app.py`. |

---

## ⚡ Performance Notes

- **Knowledge-base answers** are effectively instant (typically **1–5 ms**), since
  TF-IDF matching is a single sparse matrix operation.
- **The TF-IDF index is built once** at startup, not per request.
- **The neural model loads lazily** — only the first time it's actually needed — so
  cold starts stay fast even in full mode.
- **SQLite** uses indexed lookups on `conversation_id` and `session_id`.
- **Context window** is capped (`CONTEXT_WINDOW`, default 6 turns) to bound memory and
  model-input size.

---

## 🧭 Roadmap / Extension Ideas

- 🔁 **Streaming responses** (Server-Sent Events) for a token-by-token typing effect.
- 🤖 **Swap the neural model** for a larger one or a hosted LLM API for richer chat.
- 👤 **User accounts** to persist history across devices.
- 📊 **Analytics dashboard** page built on `/api/stats`.
- 🌐 **Multi-language** support (NLTK + multilingual models).
- 🧪 **Unit tests** for the NLP engine and API (pytest).
- 🔎 **Semantic search** upgrade (sentence-transformers) for even better intent matching.
- 🗃️ **Postgres** backend for production-scale logging.

---

## ❓ FAQ

**Is this a real company?**
No — *NexArch* and *Nova* are fictional, created to make the demo feel like a real
product's on-site assistant. Everything is easily rebranded via the knowledge base.

**Do I need a GPU?**
No. The default model runs on CPU, and lightweight mode needs no ML framework at all.

**Does it call any external API?**
No. Everything runs locally. The only network use is the one-time NLTK/model download.

**Can I use FastAPI instead of Flask?**
The spec allows either; this implementation uses Flask for simplicity. The NLP engine
and DB layer are framework-agnostic and could be reused behind FastAPI.

**Where is my data stored?**
In a local SQLite file (`nexarch.db`). Nothing leaves your machine.

---

## 📜 License

Released under the **MIT License** — free to use, modify, and learn from. Add a
`LICENSE` file with the MIT text if you plan to publish it.

---

<div align="center">

Built as a portfolio-quality demonstration of a full-stack NLP chatbot. 💜
*Have fun chatting with Nova!*

</div>
