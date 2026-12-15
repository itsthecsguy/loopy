import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const require = createRequire(import.meta.url);
const md = require('../crates/loopy-cli/web/markdown.js');

// Run the shipped app with controllable fetch promises and its real DOM handlers.
const app = readFileSync(new URL('../crates/loopy-cli/web/app.js', import.meta.url), 'utf8');

class Element {
  style = {};
  children = [];
  handlers = {};
  classList = { remove() {}, toggle() {} };
  addEventListener(type, cb) { this.handlers[type] = cb; }
  click() { return this.handlers.click(); }
  appendChild(child) { child.parent = this; this.children.push(child); }
  set innerHTML(html) { this.children = []; this.html = html; }
  get lastElementChild() { return this.children.at(-1); }
  remove() { this.parent.children = this.parent.children.filter((c) => c !== this); }
  querySelector() { return new Element(); }
  querySelectorAll() { return []; }
  setAttribute() {}
  focus() {}
  find(text) {
    if (this.textContent === text) return this;
    for (const child of this.children) {
      const match = child.find(text);
      if (match) return match;
    }
  }
}

async function openChat(fetchReply, messages = [], health = {}) {
  const elements = {};
  const el = (id) => (elements[id] ??= new Element());
  const key = 'loopy.ui.threads.v1';
  const saved = new Map([[key, JSON.stringify([{ id: 't', title: 'Test', messages }])]]);
  runInNewContext(app, {
    window: { LoopyMarkdown: md, location: { origin: 'http://localhost' } },
    document: {
      documentElement: new Element(), getElementById: el,
      createElement: () => new Element(), querySelectorAll: () => [],
    },
    localStorage: { getItem: (k) => saved.get(k), setItem: (k, v) => saved.set(k, v) },
    fetch: (url, opts) => url === '/health' ? Response.json({ model: 'test', ...health }) : fetchReply(url, opts),
    setInterval() {}, performance, AbortController, TextDecoder,
  });
  await new Promise(setImmediate);
  return {
    el,
    saved: () => JSON.parse(saved.get(key))[0].messages,
    send(text) { el('chat-input').value = text; return el('send-btn').click(); },
    retry() { return el('messages-inner').find('Regenerate').click(); },
  };
}

const delta = (content) => 'data: ' + JSON.stringify({ choices: [{ delta: { content } }] }) + '\n\n';
const done = 'data: [DONE]\n\n';
const history = [{ role: 'user', content: 'hello' }, { role: 'assistant', content: 'original' }];

test('regeneration preserves the previous answer through failure and partial retries', async () => {
  const replies = [
    () => Promise.reject(new Error('offline')),
    () => new Response(delta('partial')),
    () => new Response('data: invalid\n\n' + done),
    () => new Response(delta('replacement') + done),
  ];
  const sent = [];
  const chat = await openChat((_, opts) => {
    sent.push(JSON.parse(opts.body).messages);
    return replies.shift()();
  }, history);
  for (const message of [/offline/, /before completion/, /invalid/]) {
    await chat.retry();
    assert.match(chat.el('chat-error').textContent, message);
    assert.deepEqual(chat.saved(), history);
  }
  await chat.retry();
  assert.equal(chat.saved().length, 2);
  assert.equal(chat.saved()[1].content, 'replacement');
  for (const messages of sent) assert.deepEqual(messages, history.slice(0, 1));
});

test('late cancellation cannot end a newer request or delete its messages', async () => {
  const pending = [];
  const chat = await openChat((_, opts) => new Promise((resolve, reject) => {
    pending.push({ resolve, reject, signal: opts.signal });
  }), history);
  const old = chat.retry();
  chat.el('stop-btn').click();
  assert.ok(pending[0].signal.aborted);
  assert.deepEqual(chat.saved(), history);
  const current = chat.send('next');
  pending[0].reject(new Error('late rejection'));
  await old;
  assert.equal(chat.el('stop-btn').style.display, '');
  assert.equal(chat.el('send-btn').style.display, 'none');
  assert.equal(chat.el('chat-error').textContent, '');
  assert.ok(!pending[1].signal.aborted);
  pending[1].resolve(new Response(delta('final') + done));
  await current;
  assert.deepEqual(chat.saved().map((m) => m.content), ['hello', 'original', 'next', 'final']);
  assert.equal(chat.el('stop-btn').style.display, 'none');
});

test('a truncated first reply is visible and marked incomplete without success metrics', async () => {
  const chat = await openChat(() => new Response(delta('partial')));
  await chat.send('hello');
  const reply = chat.saved()[1];
  assert.equal(reply.content, 'partial');
  assert.equal(reply.incomplete, true);
  assert.equal(reply.stats, null);
  assert.ok(chat.el('messages-inner').find('Incomplete'));
});

test('a stopped empty reply can be retried without another user message', async () => {
  let resolveFirst;
  const responses = [new Promise((resolve) => { resolveFirst = resolve; }), new Response(delta('ok') + done)];
  const chat = await openChat(() => responses.shift());
  const first = chat.send('hello');
  chat.el('stop-btn').click();
  assert.deepEqual(chat.saved(), history.slice(0, 1));
  await chat.el('messages-inner').find('Retry').click();
  resolveFirst(new Response(delta('stale') + done));
  await first;
  assert.deepEqual(chat.saved().map((m) => m.content), ['hello', 'ok']);
});

test('base models complete only the current raw prompt and preserve whitespace on retry', async () => {
  const sent = [];
  const chat = await openChat((url, opts) => {
    sent.push({ url, body: JSON.parse(opts.body) });
    return new Response('data: {"choices":[{"text":"answer"}]}\n\n' + done);
  }, history, { supports_chat: false });
  assert.equal(chat.el('param-system').disabled, true);
  assert.equal(chat.el('reasoning-effort').disabled, true);
  assert.match(chat.el('prompt-mode').textContent, /latest prompt/);
  assert.match(chat.el('connect-code').textContent, /\/v1\/completions/);
  const prompt = '  Complete this\n    ';
  await chat.send(prompt);
  await chat.retry();
  assert.equal(sent.length, 2);
  for (const { url, body } of sent) {
    assert.equal(url, '/v1/completions');
    assert.equal(body.prompt, prompt);
    assert.equal(body.messages, undefined);
    assert.equal(body.reasoning_effort, undefined);
  }
  assert.deepEqual(chat.saved().map((m) => m.content), ['hello', 'original', prompt, 'answer']);
});

test('escapeHtml neutralizes XSS vectors', () => {
  const escaped = md.escapeHtml(`<script>alert("x&'y")</script>`);
  assert.equal(
    escaped,
    '&lt;script&gt;alert(&quot;x&amp;&#39;y&quot;)&lt;/script&gt;'
  );
});

test('renderInline blocks unsafe javascript: links and allows https/relative links', () => {
  const bad = md.renderInline('[click](javascript:alert(1))');
  assert.ok(!bad.includes('href='), `expected href blocked, got: ${bad}`);

  const good = md.renderInline('[docs](https://example.com/loopy) and **bold** `x<1`');
  assert.ok(good.includes('href="https://example.com/loopy"'));
  assert.ok(good.includes('<strong>bold</strong>'));
  assert.ok(good.includes('<code>x&lt;1</code>'));
});

test('renderMarkdown handles headings, code fences, tables, lists, and blockquotes', () => {
  const src = [
    '# Title',
    '',
    '> quoted line',
    '',
    '- item a',
    '- item b',
    '',
    '1. first',
    '2. second',
    '',
    '| Mode | Speed |',
    '| --- | --- |',
    '| MTP | 504.6 |',
    '',
    '```rust',
    'fn add(a: i32, b: i32) -> i32 { a + b }',
    '```',
  ].join('\n');

  const html = md.renderMarkdown(src);
  assert.ok(html.includes('<h1>Title</h1>'), html);
  assert.ok(html.includes('<blockquote><p>quoted line</p></blockquote>'), html);
  assert.ok(html.includes('<ul><li>item a</li><li>item b</li></ul>'), html);
  assert.ok(html.includes('<ol><li>first</li><li>second</li></ol>'), html);
  assert.ok(html.includes('<table><thead><tr><th>Mode</th><th>Speed</th></tr></thead>'), html);
  assert.ok(html.includes('<td>504.6</td>'), html);
  assert.ok(html.includes('class="code-block"'), html);
  assert.ok(html.includes('copy-code-btn'), html);
  assert.ok(html.includes('fn add(a: i32, b: i32) -&gt; i32'), html);
});

test('parseSseFrames handles CRLF, split chunks, custom events, and [DONE]', () => {
  const chunk1 =
    'event: message_start\r\ndata: {"type":"message_start"}\r\n\r\n' +
    'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n' +
    'data: {"partial":';
  const res1 = md.parseSseFrames(chunk1);
  assert.equal(res1.events.length, 2);
  assert.equal(res1.events[0].event, 'message_start');
  assert.equal(res1.events[0].data, '{"type":"message_start"}');
  assert.equal(res1.events[1].event, 'message');
  assert.equal(res1.rest, 'data: {"partial":');

  const chunk2 = res1.rest + 'true}\n\ndata: [DONE]\n\n';
  const res2 = md.parseSseFrames(chunk2);
  assert.equal(res2.events.length, 2);
  assert.equal(res2.events[0].data, '{"partial":true}');
  assert.equal(res2.events[1].data, '[DONE]');
  assert.equal(res2.rest, '');
});
