(function () {
  const { renderMarkdown, parseSseFrames, escapeHtml } = window.LoopyMarkdown;

  const STORAGE_THREADS = 'loopy.ui.threads.v1';
  const STORAGE_SETTINGS = 'loopy.ui.settings.v1';
  const STORAGE_THEME = 'loopy.ui.theme.v1';

  const DEFAULT_SETTINGS = {
    systemPrompt: '',
    temperature: 0.0,
    topP: 0.95,
    topK: 64,
    maxTokens: 1024,
    presencePenalty: 0.0,
    frequencyPenalty: 0.0,
    reasoningEffort: 'off',
    apiKey: '',
  };

  let state = {
    threads: loadJson(STORAGE_THREADS, []),
    activeThreadId: null,
    settings: { ...DEFAULT_SETTINGS, ...loadJson(STORAGE_SETTINGS, {}) },
    serverInfo: { model: 'loopy-model', backend: 'cuda', spec_mode: 'auto', max_batch: 1 },
    statusSnapshot: null,
    pending: null,
    activeSnippet: 'curl',
  };

  if (state.threads.length === 0) {
    state.threads.push(newThread());
  }
  state.activeThreadId = state.threads[0].id;

  function loadJson(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch {
      return fallback;
    }
  }

  function saveThreads() {
    try {
      localStorage.setItem(STORAGE_THREADS, JSON.stringify(state.threads));
    } catch {}
  }

  function saveSettings() {
    try {
      localStorage.setItem(STORAGE_SETTINGS, JSON.stringify(state.settings));
    } catch {}
  }

  function newThread() {
    return {
      id: 't_' + Date.now() + '_' + Math.random().toString(36).slice(2, 7),
      title: 'New chat',
      createdAt: Date.now(),
      messages: [],
    };
  }

  function currentThread() {
    return state.threads.find((t) => t.id === state.activeThreadId) || state.threads[0];
  }

  function supportsChat() {
    return state.serverInfo.supports_chat !== false;
  }

  function completionEndpoint() {
    return supportsChat() ? '/v1/chat/completions' : '/v1/completions';
  }

  function authHeaders(extra = {}) {
    const h = { ...extra };
    if (state.settings.apiKey && state.settings.apiKey.trim()) {
      h['Authorization'] = 'Bearer ' + state.settings.apiKey.trim();
    }
    return h;
  }

  // Theme setup
  const savedTheme = localStorage.getItem(STORAGE_THEME) || 'dark';
  applyTheme(savedTheme);

  function applyTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem(STORAGE_THEME, theme);
    const btn = document.getElementById('theme-toggle');
    if (btn) btn.textContent = theme === 'dark' ? 'Light theme' : 'Dark theme';
  }

  // Elements
  const navTabs = document.querySelectorAll('.nav-tab');
  const views = document.querySelectorAll('.view');
  const chatLayout = document.getElementById('chat-layout');
  const threadListEl = document.getElementById('thread-list');
  const messagesEl = document.getElementById('messages-inner');
  const messagesScrollEl = document.getElementById('messages-scroll');
  const chatInputEl = document.getElementById('chat-input');
  const sendBtn = document.getElementById('send-btn');
  const stopBtn = document.getElementById('stop-btn');
  const effortSelect = document.getElementById('reasoning-effort');
  const modelPill = document.getElementById('model-pill-name');
  const statusDot = document.getElementById('health-dot');
  const errorBannerEl = document.getElementById('chat-error');

  // Bind navigation
  navTabs.forEach((tab) => {
    tab.addEventListener('click', () => {
      const target = tab.getAttribute('data-view');
      navTabs.forEach((t) => t.classList.toggle('active', t === tab));
      views.forEach((v) => v.classList.toggle('active', v.id === 'view-' + target));
      if (target === 'connect') renderConnectSnippets();
      if (target === 'status') refreshStatus();
    });
  });

  document.getElementById('theme-toggle').addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme') || 'dark';
    applyTheme(cur === 'dark' ? 'light' : 'dark');
  });

  document.getElementById('toggle-sidebar').addEventListener('click', () => {
    chatLayout.classList.toggle('hide-sidebar');
    chatLayout.classList.toggle('show-sidebar-mobile');
  });

  document.getElementById('toggle-params').addEventListener('click', () => {
    chatLayout.classList.toggle('hide-params');
    chatLayout.classList.toggle('show-params-mobile');
  });

  document.getElementById('new-chat-btn').addEventListener('click', () => {
    if (state.pending) stopGeneration();
    const t = newThread();
    state.threads.unshift(t);
    state.activeThreadId = t.id;
    saveThreads();
    renderThreads();
    renderMessages();
    chatInputEl.focus();
  });

  document.getElementById('export-md-btn').addEventListener('click', () => {
    const t = currentThread();
    const lines = [`# ${t.title}\n`];
    for (const m of t.messages) {
      lines.push(`## ${m.role}\n`);
      if (m.reasoning) lines.push(`<details><summary>Thinking</summary>\n\n${m.reasoning}\n\n</details>\n`);
      if (m.content) lines.push(`${m.content}\n`);
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/markdown' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${t.title.replace(/[^a-z0-9_-]+/gi, '_').toLowerCase() || 'chat'}.md`;
    a.click();
    URL.revokeObjectURL(a.href);
  });

  // Bind parameter controls
  function bindRange(id, valId, prop, fmt = (v) => v) {
    const input = document.getElementById(id);
    const valEl = document.getElementById(valId);
    input.value = String(state.settings[prop]);
    valEl.textContent = fmt(state.settings[prop]);
    input.addEventListener('input', () => {
      state.settings[prop] = Number(input.value);
      valEl.textContent = fmt(state.settings[prop]);
      saveSettings();
    });
  }

  bindRange('param-temp', 'val-temp', 'temperature', (v) => Number(v).toFixed(2));
  bindRange('param-top-p', 'val-top-p', 'topP', (v) => Number(v).toFixed(2));
  bindRange('param-top-k', 'val-top-k', 'topK', (v) => String(Math.round(v)));
  bindRange('param-max-tokens', 'val-max-tokens', 'maxTokens', (v) => String(Math.round(v)));
  bindRange('param-presence', 'val-presence', 'presencePenalty', (v) => Number(v).toFixed(2));
  bindRange('param-frequency', 'val-frequency', 'frequencyPenalty', (v) => Number(v).toFixed(2));

  const sysPromptEl = document.getElementById('param-system');
  sysPromptEl.value = state.settings.systemPrompt;
  sysPromptEl.addEventListener('input', () => {
    state.settings.systemPrompt = sysPromptEl.value;
    saveSettings();
  });

  const apiKeyEl = document.getElementById('param-api-key');
  apiKeyEl.value = state.settings.apiKey;
  apiKeyEl.addEventListener('input', () => {
    state.settings.apiKey = apiKeyEl.value;
    saveSettings();
    renderConnectSnippets();
  });

  effortSelect.value = state.settings.reasoningEffort;
  effortSelect.addEventListener('change', () => {
    state.settings.reasoningEffort = effortSelect.value;
    saveSettings();
  });

  // Renderers
  function renderThreads() {
    threadListEl.innerHTML = '';
    for (const t of state.threads) {
      const btn = document.createElement('div');
      btn.className = 'thread-item' + (t.id === state.activeThreadId ? ' active' : '');
      const title = document.createElement('span');
      title.className = 'thread-title';
      title.textContent = t.title;
      btn.appendChild(title);

      const del = document.createElement('button');
      del.className = 'thread-del';
      del.type = 'button';
      del.textContent = 'x';
      del.title = 'Delete chat';
      del.addEventListener('click', (e) => {
        e.stopPropagation();
        if (state.pending && t.id === state.activeThreadId) stopGeneration();
        state.threads = state.threads.filter((x) => x.id !== t.id);
        if (state.threads.length === 0) state.threads.push(newThread());
        if (!state.threads.some((x) => x.id === state.activeThreadId)) {
          state.activeThreadId = state.threads[0].id;
        }
        saveThreads();
        renderThreads();
        renderMessages();
      });
      btn.appendChild(del);

      btn.addEventListener('click', () => {
        if (state.pending) stopGeneration();
        state.activeThreadId = t.id;
        renderThreads();
        renderMessages();
      });
      threadListEl.appendChild(btn);
    }
  }

  function renderMessages(onlyPending = false) {
    const t = currentThread();
    const pending = state.pending?.thread === t ? state.pending : null;
    // Keep saved replies intact while rendering an in-progress replacement.
    let messages = t.messages;
    if (pending && onlyPending && messagesEl.lastElementChild) {
      messagesEl.lastElementChild.remove();
      messages = [pending.reply];
    } else {
      messagesEl.innerHTML = '';
      if (pending) messages = [...messages.slice(0, pending.index), pending.reply];
    }
    if (t.messages.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'empty-state';
      empty.innerHTML =
        `<h2>${supportsChat() ? 'Start a conversation' : 'Continue a text prompt'}</h2>` +
        `<div class="muted">Running against <code>${escapeHtml(state.serverInfo.model)}</code> over <code>${completionEndpoint()}</code></div>` +
        `<div class="prompt-chips"></div>`;
      const chips = empty.querySelector('.prompt-chips');
      const samples = [
        'Explain speculative decoding with a small numerical example.',
        'Write a zero-allocation Rust ring buffer with unit tests.',
        'Summarize pros and cons of GGUF Q4_K_M vs Q8_0 quantization.',
      ];
      for (const s of samples) {
        const chip = document.createElement('button');
        chip.type = 'button';
        chip.className = 'prompt-chip';
        chip.textContent = s;
        chip.addEventListener('click', () => {
          chatInputEl.value = s;
          sendMessage();
        });
        chips.appendChild(chip);
      }
      messagesEl.appendChild(empty);
      return;
    }

    messages.forEach((m, idx) => {
      const row = document.createElement('div');
      row.className = 'msg-row ' + m.role;

      const meta = document.createElement('div');
      meta.className = 'msg-meta';
      const who = document.createElement('span');
      who.textContent = m.role === 'user' ? 'You' : state.serverInfo.model;
      meta.appendChild(who);

      if (m.incomplete) {
        const badge = document.createElement('span');
        badge.className = 'stats-badge';
        badge.textContent = 'Incomplete';
        meta.appendChild(badge);
      }
      if (m.stats) {
        const badge = document.createElement('span');
        badge.className = 'stats-badge';
        const parts = [];
        if (m.stats.tps) parts.push(`${m.stats.tps.toFixed(1)} tok/s`);
        if (m.stats.ttftMs) parts.push(`TTFT ${m.stats.ttftMs.toFixed(0)} ms`);
        if (m.stats.tokens) parts.push(`${m.stats.tokens} tok`);
        badge.textContent = parts.join(' | ');
        meta.appendChild(badge);
      }

      const actions = document.createElement('div');
      actions.className = 'msg-actions';
      const copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'msg-action-btn';
      copyBtn.textContent = 'Copy';
      copyBtn.addEventListener('click', () => {
        navigator.clipboard?.writeText(m.content || '');
        copyBtn.textContent = 'Copied';
        setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1200);
      });
      actions.appendChild(copyBtn);

      if (!state.pending && idx === t.messages.length - 1) {
        const regen = document.createElement('button');
        regen.type = 'button';
        regen.className = 'msg-action-btn';
        regen.textContent = m.role === 'assistant' ? 'Regenerate' : 'Retry';
        regen.addEventListener('click', () => regenerateLast());
        actions.appendChild(regen);
      }
      meta.appendChild(actions);
      row.appendChild(meta);

      const bubble = document.createElement('div');
      bubble.className = 'msg-bubble';

      if (m.reasoning) {
        const det = document.createElement('details');
        det.className = 'thinking-box';
        if (m.streaming && !m.content) det.open = true;
        const sum = document.createElement('summary');
        sum.textContent = m.streaming && !m.content ? 'Thinking...' : 'Reasoning';
        const body = document.createElement('div');
        body.className = 'thinking-content';
        body.textContent = m.reasoning;
        det.appendChild(sum);
        det.appendChild(body);
        bubble.appendChild(det);
      }

      if (m.content || (m.streaming && !m.reasoning)) {
        const body = document.createElement('div');
        body.className = 'md-body';
        body.innerHTML = renderMarkdown(m.content || (m.streaming ? '...' : ''));
        body.querySelectorAll('.copy-code-btn').forEach((btn) => {
          btn.addEventListener('click', () => {
            const code = btn.closest('.code-block')?.querySelector('pre code')?.textContent || '';
            navigator.clipboard?.writeText(code);
            btn.textContent = 'Copied';
            setTimeout(() => { btn.textContent = 'Copy'; }, 1200);
          });
        });
        bubble.appendChild(body);
      }

      if (m.toolCalls && m.toolCalls.length > 0) {
        const tcBox = document.createElement('div');
        tcBox.className = 'tool-calls-box';
        for (const tc of m.toolCalls) {
          const card = document.createElement('div');
          card.className = 'tool-call-card';
          card.innerHTML =
            `<div class="tool-call-head"><span>Tool: ${escapeHtml(tc.name)}</span><span>${escapeHtml(tc.id || '')}</span></div>` +
            `<div>${escapeHtml(tc.arguments || '{}')}</div>`;
          tcBox.appendChild(card);
        }
        bubble.appendChild(tcBox);
      }

      row.appendChild(bubble);
      messagesEl.appendChild(row);
    });

    messagesScrollEl.scrollTop = messagesScrollEl.scrollHeight;
  }

  function setError(msg) {
    if (!msg) {
      errorBannerEl.style.display = 'none';
      errorBannerEl.textContent = '';
    } else {
      errorBannerEl.style.display = 'block';
      errorBannerEl.textContent = msg;
    }
  }

  function finishGeneration(request, complete) {
    if (state.pending !== request) return;
    state.pending = null;
    const { thread, reply, index } = request;
    const partial = reply.content || reply.reasoning || reply.toolCalls.length;
    // Keep partial output from a new reply, but never replace an existing
    // answer with a partial retry. An empty cancellation leaves no placeholder.
    if (complete || (partial && index === thread.messages.length)) {
      reply.streaming = false;
      reply.incomplete = !complete;
      thread.messages[index] = reply;
    }
    sendBtn.style.display = '';
    stopBtn.style.display = 'none';
    saveThreads();
    renderMessages();
  }

  function stopGeneration() {
    const request = state.pending;
    if (!request) return;
    request.controller.abort();
    finishGeneration(request, false);
  }

  stopBtn.addEventListener('click', stopGeneration);

  function regenerateLast() {
    const t = currentThread();
    if (state.pending || !t.messages.length) return;
    const replace = t.messages[t.messages.length - 1].role === 'assistant';
    return streamAssistantReply(t, replace);
  }

  function sendMessage() {
    const text = supportsChat() ? chatInputEl.value.trim() : chatInputEl.value;
    if (!text.trim() || state.pending) return;
    const t = currentThread();
    t.messages.push({ role: 'user', content: text });
    if (t.title === 'New chat') {
      t.title = text.slice(0, 44);
    }
    chatInputEl.value = '';
    chatInputEl.style.height = 'auto';
    saveThreads();
    renderThreads();
    return streamAssistantReply(t);
  }

  async function streamAssistantReply(thread, replace = false) {
    if (state.pending) return;
    const index = thread.messages.length - (replace ? 1 : 0);
    setError('');
    const chat = supportsChat();
    const input = chat
      ? { messages: [], reasoning_effort: state.settings.reasoningEffort }
      : { prompt: thread.messages[index - 1].content };
    if (chat) {
      if (state.settings.systemPrompt.trim()) {
        input.messages.push({ role: 'system', content: state.settings.systemPrompt.trim() });
      }
      for (const m of thread.messages.slice(0, index)) {
        input.messages.push({ role: m.role, content: m.content });
      }
    }

    const assistantMsg = {
      role: 'assistant',
      content: '',
      reasoning: '',
      toolCalls: [],
      streaming: true,
      stats: null,
    };
    const controller = new AbortController();
    const request = { controller, thread, index, reply: assistantMsg };
    state.pending = request;
    sendBtn.style.display = 'none';
    stopBtn.style.display = '';
    renderMessages();

    const tStart = performance.now();
    let firstTokenAt = null;
    let completionTokens = 0;
    let complete = false;
    let reader;

    try {
      const resp = await fetch(completionEndpoint(), {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        signal: controller.signal,
        body: JSON.stringify({
          model: state.serverInfo.model,
          ...input,
          stream: true,
          stream_options: { include_usage: true },
          temperature: state.settings.temperature,
          top_p: state.settings.topP,
          top_k: state.settings.topK,
          max_tokens: state.settings.maxTokens,
          presence_penalty: state.settings.presencePenalty,
          frequency_penalty: state.settings.frequencyPenalty,
        }),
      });

      if (state.pending !== request) return;
      if (!resp.ok) {
        let errMsg = `HTTP ${resp.status}`;
        try {
          const j = await resp.json();
          if (j?.error?.message) errMsg = `${resp.status}: ${j.error.message}`;
        } catch {}
        if (state.pending !== request) return;
        if (resp.status === 401) {
          chatLayout.classList.remove('hide-params');
          errMsg += ' (Enter your API key in the right Parameters panel.)';
        }
        throw new Error(errMsg);
      }

      reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let sseBuf = '';

      stream: while (true) {
        const { done, value } = await reader.read();
        if (state.pending !== request) return;
        if (done) throw new Error('The reply stream ended before completion.');
        sseBuf += decoder.decode(value, { stream: true });
        const { events, rest } = parseSseFrames(sseBuf);
        sseBuf = rest;

        for (const ev of events) {
          if (ev.data === '[DONE]') break stream;
          let chunk;
          try {
            chunk = JSON.parse(ev.data);
          } catch {
            throw new Error('The server sent an invalid reply frame.');
          }
          if (chunk.error) {
            throw new Error(chunk.error.message || 'Server error');
          }
          if (chunk.usage && typeof chunk.usage.completion_tokens === 'number') {
            completionTokens = chunk.usage.completion_tokens;
          }
          const choice = chunk.choices?.[0];
          const delta = chat ? choice?.delta : { content: choice?.text };
          if (!delta) continue;

          if (delta.reasoning_content) {
            if (!firstTokenAt) firstTokenAt = performance.now();
            assistantMsg.reasoning += delta.reasoning_content;
          }
          if (delta.content) {
            if (!firstTokenAt) firstTokenAt = performance.now();
            assistantMsg.content += delta.content;
          }
          if (Array.isArray(delta.tool_calls)) {
            if (!firstTokenAt) firstTokenAt = performance.now();
            for (const tc of delta.tool_calls) {
              assistantMsg.toolCalls.push({
                id: tc.id || '',
                name: tc.function?.name || '',
                arguments: tc.function?.arguments || '',
              });
            }
          }
        }
        if (events.length) renderMessages(true);
      }

      const tEnd = performance.now();
      const ttftMs = firstTokenAt ? firstTokenAt - tStart : tEnd - tStart;
      const decodeMs = firstTokenAt ? Math.max(1, tEnd - firstTokenAt) : Math.max(1, tEnd - tStart);
      const tps = completionTokens > 1 ? ((completionTokens - 1) / (decodeMs / 1000)) : 0;
      assistantMsg.stats = { ttftMs, tps, tokens: completionTokens };
      complete = true;
    } catch (err) {
      if (state.pending === request && !controller.signal.aborted) {
        setError(err.message || String(err));
      }
    } finally {
      if (reader) reader.cancel().catch(() => {});
      finishGeneration(request, complete);
    }
  }

  sendBtn.addEventListener('click', sendMessage);
  chatInputEl.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });
  chatInputEl.addEventListener('input', () => {
    chatInputEl.style.height = 'auto';
    chatInputEl.style.height = Math.min(chatInputEl.scrollHeight, 180) + 'px';
  });

  // Connect snippets
  function renderConnectSnippets() {
    const base = window.location.origin;
    const v1 = base + '/v1';
    const model = state.serverInfo.model;
    const apiKey = state.settings.apiKey.trim() || 'not-needed';
    const chat = supportsChat();
    const prompt = chat ? 'Explain speculative decoding briefly.' : 'The first thing I noticed was';
    const input = chat ? { messages: [{ role: 'user', content: prompt }] } : { prompt };
    const [field, value] = Object.entries(input)[0];
    const resource = chat ? 'chat.completions' : 'completions';
    const body = JSON.stringify({ model, ...input, temperature: 0.6, stream: true }, null, 2);
    const quote = (s) => "'" + s.replaceAll("'", "'\\''") + "'";
    const snippets = {
      curl: `curl ${base}${completionEndpoint()} \\\n  -H "Content-Type: application/json" \\\n  -H ${quote('Authorization: Bearer ' + apiKey)} \\\n  -d ${quote(body)}`,
      python: `from openai import OpenAI\n\nclient = OpenAI(base_url=${JSON.stringify(v1)}, api_key=${JSON.stringify(apiKey)})\n\nstream = client.${resource}.create(\n    model=${JSON.stringify(model)},\n    ${field}=${JSON.stringify(value)},\n    temperature=0.6,\n    stream=True,\n)\nfor chunk in stream:\n    if not chunk.choices:\n        continue\n    delta = chunk.choices[0].${chat ? 'delta.content' : 'text'}\n    if delta:\n        print(delta, end="", flush=True)`,
      typescript: `import OpenAI from "openai";\n\nconst client = new OpenAI({ baseURL: ${JSON.stringify(v1)}, apiKey: ${JSON.stringify(apiKey)} });\n\nconst res = await client.${resource}.create({\n  model: ${JSON.stringify(model)},\n  ${field}: ${JSON.stringify(value)},\n  temperature: 0.6,\n});\nconsole.log(res.choices[0].${chat ? 'message.content' : 'text'});`,
      anthropic: `import Anthropic from "@anthropic-ai/sdk";\n\nconst client = new Anthropic({ baseURL: ${JSON.stringify(base)}, apiKey: ${JSON.stringify(apiKey)} });\n\nconst msg = await client.messages.create({\n  model: ${JSON.stringify(model)},\n  max_tokens: 512,\n  messages: [{ role: "user", content: "Hello from Anthropic SDK!" }],\n});\nconsole.log(msg.content);`,
      cursor: '// OpenAI-compatible client settings (Cursor, Continue, OpenWebUI)\n' +
        JSON.stringify({ baseURL: v1, apiKey, model }, null, 2),
    };
    if (!chat) {
      snippets.anthropic = snippets.cursor =
        'This base model supports /v1/completions only. Use the curl, Python or TypeScript tab.';
    }
    const codeEl = document.getElementById('connect-code');
    if (codeEl) codeEl.textContent = snippets[state.activeSnippet] || snippets.curl;
    const baseEl = document.getElementById('connect-base-url');
    if (baseEl) baseEl.textContent = v1;
    const modelEl = document.getElementById('connect-model-id');
    if (modelEl) modelEl.textContent = model;
  }

  document.querySelectorAll('.snippet-tab').forEach((tab) => {
    tab.addEventListener('click', () => {
      state.activeSnippet = tab.getAttribute('data-snippet');
      document.querySelectorAll('.snippet-tab').forEach((t) => t.classList.toggle('active', t === tab));
      renderConnectSnippets();
    });
  });

  document.getElementById('copy-snippet-btn').addEventListener('click', (e) => {
    const text = document.getElementById('connect-code').textContent || '';
    navigator.clipboard?.writeText(text);
    e.target.textContent = 'Copied';
    setTimeout(() => { e.target.textContent = 'Copy snippet'; }, 1200);
  });

  document.getElementById('test-api-btn').addEventListener('click', async () => {
    const outEl = document.getElementById('test-api-result');
    outEl.textContent = 'Sending test request...';
    const t0 = performance.now();
    try {
      const resp = await fetch(completionEndpoint(), {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({
          model: state.serverInfo.model,
          ...(supportsChat()
            ? { messages: [{ role: 'user', content: 'Reply with exactly: OK' }] }
            : { prompt: 'The answer is' }),
          max_tokens: 16,
          temperature: 0.0,
          stream: false,
        }),
      });
      const json = await resp.json();
      const dt = (performance.now() - t0).toFixed(0);
      outEl.textContent = `HTTP ${resp.status} in ${dt} ms:\n` + JSON.stringify(json, null, 2);
    } catch (err) {
      outEl.textContent = 'Error: ' + err.message;
    }
  });

  // Health + Status polling
  async function refreshHealth() {
    try {
      const r = await fetch('/health');
      const j = await r.json();
      const changed = supportsChat() !== (j.supports_chat !== false);
      state.serverInfo = j;
      if (changed) {
        const chat = supportsChat();
        effortSelect.disabled = !chat;
        sysPromptEl.disabled = !chat;
        chatInputEl.placeholder = chat
          ? 'Send a message... (Shift+Enter for newline)'
          : 'Enter a text prompt to continue...';
        document.getElementById('prompt-mode').textContent = chat
          ? 'OpenAI-compatible SSE stream'
          : 'Base model. Only the latest prompt is sent.';
        document.getElementById('test-api-endpoint').textContent = completionEndpoint();
        document.getElementById('connect-title').textContent = chat
          ? 'Connect an OpenAI or Anthropic client' : 'Connect an OpenAI text completion client';
        renderMessages();
        renderConnectSnippets();
      }
      modelPill.textContent = j.model || 'loopy';
      statusDot.className = 'status-dot online';
    } catch {
      statusDot.className = 'status-dot offline';
    }
  }

  async function refreshStatus() {
    const grid = document.getElementById('status-metrics-grid');
    if (!grid) return;
    try {
      const r = await fetch('/v1/status', { headers: authHeaders() });
      if (!r.ok) {
        grid.innerHTML = `<div class="error-banner">HTTP ${r.status} reading /v1/status</div>`;
        return;
      }
      const s = await r.json();
      state.statusSnapshot = s;
      const rssGb = (s.peak_rss_bytes / (1024 ** 3)).toFixed(2) + ' GB';
      const tiles = [
        ['Model', s.model],
        ['Backend', `${s.backend} (${s.spec_mode})`],
        ['Batch Slots', `${s.active_requests} / ${s.max_batch}`],
        ['Queue Depth', String(s.queued_requests)],
        ['Total Requests', String(s.total_requests)],
        ['Completion Tokens', String(s.total_completion_tokens)],
        ['Avg Decode Speed', `${Number(s.avg_decode_tok_s || 0).toFixed(1)} tok/s`],
        ['Avg TTFT', `${Number(s.avg_ttft_ms || 0).toFixed(1)} ms`],
        ['Context Limit', String(s.ctx_size)],
        ['Peak Host RSS', rssGb],
        ['Uptime', `${s.uptime_secs} s`],
      ];
      grid.innerHTML = tiles
        .map(
          ([k, v]) =>
            `<div class="metric-tile"><div class="metric-label">${escapeHtml(k)}</div>` +
            `<div class="metric-value">${escapeHtml(v)}</div></div>`
        )
        .join('');
    } catch (err) {
      grid.innerHTML = `<div class="error-banner">${escapeHtml(err.message)}</div>`;
    }
  }

  // Init
  renderThreads();
  renderMessages();
  refreshHealth().then(() => {
    renderMessages();
    renderConnectSnippets();
  });
  setInterval(refreshHealth, 10000);
  setInterval(() => {
    if (document.getElementById('view-status').classList.contains('active')) {
      refreshStatus();
    }
  }, 2500);
})();
