/* ══════════════════════════════════════════════════════════════════
   NexArch AI Chatbot — front-end controller
   Talks to the Flask JSON API, renders the chat, manages the sidebar of
   past conversations, typing indicator, and session-persistent history.
   ══════════════════════════════════════════════════════════════════ */

(() => {
  "use strict";

  // ── DOM refs ──────────────────────────────────────────────────────
  const el = {
    messages:    document.getElementById("messages"),
    welcome:     document.getElementById("welcome"),
    form:        document.getElementById("chatForm"),
    input:       document.getElementById("input"),
    sendBtn:     document.getElementById("sendBtn"),
    convoList:   document.getElementById("convoList"),
    convosEmpty: document.getElementById("convosEmpty"),
    newChatBtn:  document.getElementById("newChatBtn"),
    clearBtn:    document.getElementById("clearBtn"),
    chatTitle:   document.getElementById("chatTitle"),
    statLine:    document.getElementById("statLine"),
    sidebar:     document.getElementById("sidebar"),
    backdrop:    document.getElementById("backdrop"),
    sidebarOpen: document.getElementById("sidebarOpen"),
    sidebarClose:document.getElementById("sidebarClose"),
    suggestions: document.getElementById("suggestions"),
  };

  // ── State ─────────────────────────────────────────────────────────
  let currentConversationId = null;
  let isSending = false;

  // ── Small utilities ───────────────────────────────────────────────
  const api = {
    async post(url, body) {
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body || {}),
      });
      return res.json();
    },
    async get(url) {
      const res = await fetch(url);
      return res.json();
    },
    async del(url) {
      const res = await fetch(url, { method: "DELETE" });
      return res.json();
    },
  };

  /** Escape HTML to prevent injection, then apply a tiny markdown subset. */
  function formatContent(text) {
    const escaped = text
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
    return escaped
      // **bold**
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      // bare URLs → links
      .replace(
        /(https?:\/\/[^\s]+)/g,
        '<a href="$1" target="_blank" rel="noopener">$1</a>'
      )
      // email addresses → mailto
      .replace(
        /([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})/g,
        '<a href="mailto:$1">$1</a>'
      );
  }

  function scrollToBottom() {
    el.messages.scrollTop = el.messages.scrollHeight;
  }

  function hideWelcome() {
    if (el.welcome) el.welcome.style.display = "none";
  }

  // ── Rendering ─────────────────────────────────────────────────────
  function renderMessage(role, content, meta) {
    hideWelcome();
    const row = document.createElement("div");
    row.className = `msg ${role === "user" ? "user" : "bot"}`;

    const avatar = document.createElement("div");
    avatar.className = `avatar ${role === "user" ? "user" : "bot"}`;
    avatar.textContent = role === "user" ? "You".charAt(0) : "N";

    const col = document.createElement("div");

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.innerHTML = formatContent(content);
    col.appendChild(bubble);

    if (meta) {
      const m = document.createElement("div");
      m.className = "msg__meta";
      let html = "";
      if (meta.source) {
        const label = {
          knowledge_base: "Knowledge base",
          neural: "Neural model",
          fallback: "Fallback",
          rule: "Assistant",
        }[meta.source] || meta.source;
        html += `<span class="badge">${label}</span>`;
      }
      if (typeof meta.response_time_ms === "number") {
        html += `<span class="badge">${meta.response_time_ms} ms</span>`;
      }
      m.innerHTML = html;
      col.appendChild(m);
    }

    row.appendChild(avatar);
    row.appendChild(col);
    el.messages.appendChild(row);
    scrollToBottom();
    return row;
  }

  function showTyping() {
    hideWelcome();
    const row = document.createElement("div");
    row.className = "msg bot";
    row.id = "typingRow";
    row.innerHTML = `
      <div class="avatar bot">N</div>
      <div class="bubble">
        <div class="typing"><span></span><span></span><span></span></div>
      </div>`;
    el.messages.appendChild(row);
    scrollToBottom();
  }

  function removeTyping() {
    const row = document.getElementById("typingRow");
    if (row) row.remove();
  }

  // ── Conversation flow ─────────────────────────────────────────────
  async function sendMessage(text) {
    if (isSending || !text.trim()) return;
    isSending = true;
    el.sendBtn.disabled = true;

    renderMessage("user", text);
    el.input.value = "";
    autoResize();
    showTyping();

    try {
      const data = await api.post("/api/chat", {
        message: text,
        conversation_id: currentConversationId,
      });
      removeTyping();

      if (data.error) {
        renderMessage("bot", "⚠️ " + data.error);
      } else {
        currentConversationId = data.conversation_id;
        renderMessage("bot", data.reply, data.meta);
        if (data.is_new_conversation) {
          await loadConversations();
        }
      }
    } catch (err) {
      removeTyping();
      renderMessage("bot", "⚠️ I couldn't reach the server. Please check your connection and try again.");
    } finally {
      isSending = false;
      el.sendBtn.disabled = false;
      el.input.focus();
      refreshStats();
    }
  }

  async function loadConversations() {
    const data = await api.get("/api/conversations");
    const convos = data.conversations || [];
    el.convoList.innerHTML = "";

    if (convos.length === 0) {
      const p = document.createElement("p");
      p.className = "convos__empty";
      p.textContent = "No conversations yet.";
      el.convoList.appendChild(p);
      return;
    }

    for (const c of convos) {
      const item = document.createElement("div");
      item.className = "convo" + (c.id === currentConversationId ? " active" : "");
      item.dataset.id = c.id;
      item.innerHTML = `
        <span class="convo__icon">
          <svg viewBox="0 0 24 24" width="16" height="16"><path d="M4 5h16v11H8l-4 4V5z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/></svg>
        </span>
        <span class="convo__title">${escapeText(c.title)}</span>
        <button class="convo__del" title="Delete conversation" aria-label="Delete conversation">
          <svg viewBox="0 0 24 24" width="15" height="15"><path d="M4 7h16M9 7V5h6v2M6 7l1 12h10l1-12" stroke="currentColor" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </button>`;

      item.addEventListener("click", (e) => {
        if (e.target.closest(".convo__del")) return;
        openConversation(c.id);
      });
      item.querySelector(".convo__del").addEventListener("click", (e) => {
        e.stopPropagation();
        deleteConversation(c.id);
      });

      el.convoList.appendChild(item);
    }
  }

  async function openConversation(id) {
    const data = await api.get(`/api/conversations/${id}`);
    if (data.error) return;

    currentConversationId = id;
    el.chatTitle.textContent = data.title || "Chat";
    el.messages.innerHTML = "";

    if (!data.messages || data.messages.length === 0) {
      renderMessage("bot", "This conversation is empty. Say hi to Nova! 👋");
    } else {
      for (const m of data.messages) {
        renderMessage(m.role, m.content);
      }
    }
    markActive(id);
    closeSidebarMobile();
  }

  async function deleteConversation(id) {
    await api.del(`/api/conversations/${id}`);
    if (id === currentConversationId) {
      startNewChat(false);
    }
    await loadConversations();
    refreshStats();
  }

  function startNewChat(reload = true) {
    currentConversationId = null;
    el.chatTitle.textContent = "New chat";
    el.messages.innerHTML = "";
    // Re-show the welcome panel by rebuilding it.
    el.messages.appendChild(welcomeClone());
    bindSuggestions();
    markActive(null);
    if (reload) loadConversations();
    el.input.focus();
  }

  async function clearCurrent() {
    if (!currentConversationId) {
      startNewChat();
      return;
    }
    await api.post(`/api/conversations/${currentConversationId}/clear`, {});
    startNewChat();
  }

  // ── Helpers for sidebar / welcome ─────────────────────────────────
  function markActive(id) {
    document.querySelectorAll(".convo").forEach((c) => {
      c.classList.toggle("active", Number(c.dataset.id) === id);
    });
  }

  // Keep a pristine copy of the welcome markup to restore on "new chat".
  const welcomeTemplate = el.welcome ? el.welcome.cloneNode(true) : null;
  function welcomeClone() {
    return welcomeTemplate
      ? welcomeTemplate.cloneNode(true)
      : document.createElement("div");
  }

  function bindSuggestions() {
    document.querySelectorAll(".chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        sendMessage(chip.dataset.prompt);
      });
    });
  }

  function escapeText(t) {
    const d = document.createElement("div");
    d.textContent = t;
    return d.innerHTML;
  }

  async function refreshStats() {
    try {
      const s = await api.get("/api/stats");
      el.statLine.textContent =
        `${s.interactions_logged} interactions · ${s.avg_response_ms} ms avg`;
    } catch (_) { /* non-critical */ }
  }

  // ── Composer behaviour ────────────────────────────────────────────
  function autoResize() {
    el.input.style.height = "auto";
    el.input.style.height = Math.min(el.input.scrollHeight, 180) + "px";
  }

  // ── Mobile sidebar ────────────────────────────────────────────────
  function openSidebarMobile() {
    el.sidebar.classList.add("open");
    el.backdrop.classList.add("show");
  }
  function closeSidebarMobile() {
    el.sidebar.classList.remove("open");
    el.backdrop.classList.remove("show");
  }

  // ── Wire up events ────────────────────────────────────────────────
  el.form.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage(el.input.value);
  });

  el.input.addEventListener("input", autoResize);
  el.input.addEventListener("keydown", (e) => {
    // Enter sends, Shift+Enter makes a newline.
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage(el.input.value);
    }
  });

  el.newChatBtn.addEventListener("click", () => startNewChat());
  el.clearBtn.addEventListener("click", clearCurrent);
  el.sidebarOpen.addEventListener("click", openSidebarMobile);
  el.sidebarClose.addEventListener("click", closeSidebarMobile);
  el.backdrop.addEventListener("click", closeSidebarMobile);

  // ── Init ──────────────────────────────────────────────────────────
  bindSuggestions();
  loadConversations();
  refreshStats();
  el.input.focus();
})();
