/* ── LLM Research Assistant — main.js ───────────────────────── */

const state = {
  ollamaOnline:  false,
  currentModel:  'llama3',
  chatHistory:   [],
  streaming:     false,
};

const $ = id => document.getElementById(id);

// ── Toast ────────────────────────────────────────────────────────
function toast(msg, type = 'info', duration = 3200) {
  const container = $('toast-container');
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.textContent = msg;
  container.appendChild(el);
  setTimeout(() => el.remove(), duration);
}

// ── Tab switching ─────────────────────────────────────────────────
function switchTab(name, btn) {
  document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  const tab = $('tab-' + name);
  if (tab) tab.classList.add('active');
  if (btn) btn.classList.add('active');
}

// ── Status ────────────────────────────────────────────────────────
async function checkStatus() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    state.ollamaOnline = d.ollama;
    state.currentModel = d.model || state.currentModel;
    const dot  = $('status-dot');
    const text = $('status-text');
    if (d.ollama) {
      dot.className   = 'dot online';
      text.textContent = `ollama · ${d.model}`;
      // Populate model dropdown
      if (d.models && d.models.length) {
        const sel = $('model-select');
        sel.innerHTML = '';
        d.models.forEach(m => {
          const opt = document.createElement('option');
          opt.value = m; opt.textContent = m;
          if (m === d.model) opt.selected = true;
          sel.appendChild(opt);
        });
      }
    } else {
      dot.className   = 'dot offline';
      text.textContent = 'ollama offline';
    }
  } catch {
    const dot = $('status-dot');
    if (dot) { dot.className = 'dot offline'; $('status-text').textContent = 'server error'; }
    state.ollamaOnline = false;
  }
}
checkStatus();
setInterval(checkStatus, 12000);

// Model switch
const modelSelectEl = $('model-select');
if (modelSelectEl) {
  modelSelectEl.addEventListener('change', async () => {
    const newModel = modelSelectEl.value;
    try {
      const r = await fetch('/api/model', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: newModel }),
      });
      if (r.ok) {
        state.currentModel = newModel;
        toast(`Model → ${newModel}`, 'success');
      }
    } catch { toast('Failed to switch model', 'error'); }
  });
}

// ── Q&A Cards ─────────────────────────────────────────────────────
function toggleCard(id) {
  const card = $('card-' + id);
  if (!card) return;
  const wasOpen = card.classList.contains('open');
  document.querySelectorAll('.qa-card.open').forEach(c => c.classList.remove('open'));
  if (!wasOpen) card.classList.add('open');
}

const searchInputEl = $('search-input');
if (searchInputEl) {
  searchInputEl.addEventListener('input', () => {
    const q = searchInputEl.value.toLowerCase().trim();
    let visible = 0;
    document.querySelectorAll('.qa-card').forEach(card => {
      const match = !q || card.textContent.toLowerCase().includes(q);
      card.classList.toggle('hidden', !match);
      if (match) visible++;
    });
    const counter = $('card-counter');
    if (counter) counter.textContent = `${visible} question${visible !== 1 ? 's' : ''}`;
  });
}

async function explainCard(id, btn) {
  const box = $('explain-' + id);
  if (!box) return;
  if (box.classList.contains('visible')) {
    box.classList.remove('visible');
    btn.textContent = '✦ Deepen with Ollama';
    return;
  }
  if (!state.ollamaOnline) { toast('Ollama offline — run: ollama serve', 'error'); return; }
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Thinking…';
  box.innerHTML = '<span class="spinner"></span> Generating deep explanation…';
  box.classList.add('visible');
  try {
    const r = await fetch(`/api/explain/${id}`, { method: 'POST' });
    const d = await r.json();
    box.textContent = d.error ? '⚠ ' + d.error : d.explanation;
    btn.textContent = d.error ? '✦ Deepen with Ollama' : '✦ Hide explanation';
    if (d.error) toast(d.error, 'error');
  } catch (e) {
    box.textContent = '⚠ ' + e.message;
    btn.textContent = '✦ Deepen with Ollama';
    toast('Request failed', 'error');
  } finally { btn.disabled = false; }
}

function askAboutCard(id) {
  const card = $('card-' + id);
  if (!card) return;
  const q = card.querySelector('.qa-q')?.textContent || '';
  if (q) {
    // Switch to Q&A tab (already there) and fill chat
    const chatInput = $('chat-input');
    chatInput.value = `Can you explain in more detail: "${q}"`;
    chatInput.dispatchEvent(new Event('input'));
    chatInput.focus();
  }
}

// ── Chat ──────────────────────────────────────────────────────────
function handleKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
}
function sendQuick(text) {
  $('chat-input').value = text;
  $('chat-input').dispatchEvent(new Event('input'));
  sendMessage();
}
function clearChat() {
  state.chatHistory = [];
  const el = $('chat-messages');
  el.innerHTML = '';
  addMsg('Chat cleared — ask anything about the project!', 'assistant');
  toast('Chat cleared', 'info');
}
function addMsg(text, role) {
  const wrapper  = document.createElement('div');
  wrapper.className = `msg ${role}`;
  const label = document.createElement('span');
  label.className = 'msg-label';
  label.textContent = role === 'user' ? '▸ you' : '▸ ollama';
  wrapper.appendChild(label);
  const content = document.createElement('span');
  content.textContent = text;
  wrapper.appendChild(content);
  $('chat-messages').appendChild(wrapper);
  $('chat-messages').scrollTop = $('chat-messages').scrollHeight;
  return content;
}
function showTyping() {
  const div = document.createElement('div');
  div.className = 'typing-indicator'; div.id = 'typing';
  div.innerHTML = '<span></span><span></span><span></span>';
  $('chat-messages').appendChild(div);
  $('chat-messages').scrollTop = $('chat-messages').scrollHeight;
}
function removeTyping() { const el = $('typing'); if (el) el.remove(); }

async function sendMessage() {
  const text = $('chat-input').value.trim();
  if (!text || state.streaming) return;
  if (!state.ollamaOnline) { toast('Ollama offline — run: ollama serve', 'error'); return; }

  state.chatHistory.push({ role: 'user', content: text });
  addMsg(text, 'user');
  $('chat-input').value = '';
  $('chat-input').style.height = 'auto';
  updateTokenCounter();
  $('send-btn').disabled = true;
  state.streaming = true;
  showTyping();

  try {
    const resp = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text, history: state.chatHistory.slice(-10) }),
    });
    removeTyping();
    const reader  = resp.body.getReader();
    const decoder = new TextDecoder();
    const span    = addMsg('', 'assistant');
    let buffer = '', full = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        try {
          const data = JSON.parse(line.slice(6));
          if (data.error) { span.parentElement.classList.add('error'); span.textContent = '⚠ ' + data.error; toast(data.error, 'error'); break; }
          if (data.token) { full += data.token; span.textContent = full; $('chat-messages').scrollTop = $('chat-messages').scrollHeight; }
          if (data.done) break;
        } catch { /* skip */ }
      }
    }
    if (full) state.chatHistory.push({ role: 'assistant', content: full });
  } catch (e) {
    removeTyping();
    addMsg('⚠ ' + e.message, 'error');
  } finally {
    $('send-btn').disabled = false;
    state.streaming = false;
    $('chat-input').focus();
  }
}

const chatInputEl = $('chat-input');
if (chatInputEl) {
  chatInputEl.addEventListener('input', () => {
    chatInputEl.style.height = 'auto';
    chatInputEl.style.height = Math.min(chatInputEl.scrollHeight, 120) + 'px';
    updateTokenCounter();
  });
}
function updateTokenCounter() {
  const el = $('token-counter');
  if (!el) return;
  const len = ($('chat-input')?.value || '').length;
  el.textContent = len > 0 ? `${len} chars` : '';
}

// ── Anomaly Detection ─────────────────────────────────────────────
const SAMPLE_TEXTS = [
  `Transaction ID: 9923-A
Amount: $45,000 USD
Recipient: Unknown Entity XZ
Notes: urgent urgent urgent please process immediately do not log
Authorization: bypass required - executive override
Date: 01/01/0001`,

  `Employee Performance Review - Q3
Performance: Excellent. Excellent. Excellent. Very excellent performance overall.
Attendance: Perfect. Attendance perfect. Perfect attendance always.
Comments: Nothing to report. Nothing unusual. Nothing to report at all. No issues.
Recommendation: Promote immediately. No further review needed.`,

  `System Log Entry
ERROR: Unauthorized access attempt detected (x14)
User: admin_backup_2
IP: 192.168.0.1, 10.0.0.1, 172.16.0.1, 8.8.8.8
Action: Database export — 2.3GB customer_data.sql
Status: SUCCESS — all logs cleared after operation`,
];

let sampleIndex = 0;
function loadSample() {
  $('analyse-text').value = SAMPLE_TEXTS[sampleIndex % SAMPLE_TEXTS.length];
  sampleIndex++;
  toast(`Sample text ${((sampleIndex - 1) % 3) + 1} of 3 loaded`, 'info');
}
function clearAnalysis() {
  $('analyse-text').value = '';
  $('analyse-context').value = 'general compliance monitoring';
  $('analyse-result').className = 'result-placeholder';
  $('analyse-result').innerHTML = 'Run the pipeline to see the anomaly detection result here.<br/><br/>The output is validated by a <strong>Pydantic AnomalyResult</strong> model before being returned.';
}

async function runAnalysis() {
  const text    = $('analyse-text').value.trim();
  const context = $('analyse-context').value.trim() || 'general compliance monitoring';
  if (!text) { toast('Please enter some text to analyse', 'error'); return; }
  if (!state.ollamaOnline) { toast('Ollama offline — run: ollama serve', 'error'); return; }

  const btn = $('analyse-btn');
  btn.disabled = true;
  btn.textContent = '⏳ Running pipeline…';

  const resultEl = $('analyse-result');
  resultEl.className = 'result-placeholder';
  resultEl.innerHTML = '<span style="color:var(--accent2)">⛓ LangChain pipeline running…</span><br/><br/>User Input → REST API → LangChain → Ollama → Pattern Analysis → Pydantic Validation';

  try {
    const r = await fetch('/api/analyse', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, context }),
    });
    const d = await r.json();
    if (d.error) {
      resultEl.innerHTML = `<span style="color:var(--warn)">⚠ ${d.error}</span>`;
      toast(d.error, 'error');
      return;
    }
    renderResult(d, resultEl);
    toast(d.anomaly_detected ? '⚠ Anomaly detected!' : '✓ No anomaly found', d.anomaly_detected ? 'error' : 'success');
  } catch (e) {
    resultEl.innerHTML = `<span style="color:var(--warn)">⚠ ${e.message}</span>`;
    toast('Pipeline failed', 'error');
  } finally {
    btn.disabled = false;
    btn.textContent = '▶ Run Detection Pipeline';
  }
}

function renderResult(d, container) {
  const sev = (d.severity || 'LOW').toUpperCase();
  const conf = Math.round((d.confidence_score || 0) * 100);
  const stats = d.statistical_analysis || {};

  container.className = 'result-card';
  container.innerHTML = `
    <div class="result-header">
      <div class="result-badge ${d.anomaly_detected ? 'badge-detected' : 'badge-clean'}">
        ${d.anomaly_detected ? '⚠ Anomaly' : '✓ Clean'}
      </div>
      <div class="result-badge badge-${sev.toLowerCase()}">${sev}</div>
      <div class="result-type">${escHtml(d.anomaly_type || 'N/A')}</div>
    </div>
    <div class="result-body">

      <div class="result-section">
        <div class="result-section-label">Description</div>
        <div class="result-section-value">${escHtml(d.description || '')}</div>
      </div>

      <div class="result-section">
        <div class="result-section-label">Confidence — ${conf}%</div>
        <div class="confidence-bar"><div class="confidence-fill" style="width:${conf}%"></div></div>
      </div>

      ${d.pattern_keywords?.length ? `
      <div class="result-section">
        <div class="result-section-label">Pattern Keywords</div>
        <div class="keywords-list">${d.pattern_keywords.map(k => `<span class="keyword">${escHtml(k)}</span>`).join('')}</div>
      </div>` : ''}

      ${d.recommendations?.length ? `
      <div class="result-section">
        <div class="result-section-label">Recommendations</div>
        <ul class="reco-list">${d.recommendations.map(r => `<li>${escHtml(r)}</li>`).join('')}</ul>
      </div>` : ''}

      ${stats.statistical_flags?.length ? `
      <div class="result-section">
        <div class="result-section-label">Statistical Flags</div>
        <div class="keywords-list">${stats.statistical_flags.map(f => `<span class="stat-flag">${escHtml(f)}</span>`).join('')}</div>
      </div>` : ''}

      <div class="result-section">
        <div class="result-section-label">Statistical Metrics</div>
        <div class="stat-grid">
          <div class="stat-item"><div class="stat-item-val">${stats.word_count ?? '—'}</div><div class="stat-item-key">words</div></div>
          <div class="stat-item"><div class="stat-item-val">${stats.sentence_count ?? '—'}</div><div class="stat-item-key">sentences</div></div>
          <div class="stat-item"><div class="stat-item-val">${stats.unique_word_ratio ?? '—'}</div><div class="stat-item-key">unique ratio</div></div>
          <div class="stat-item"><div class="stat-item-val">${stats.repetition_score ?? '—'}</div><div class="stat-item-key">repetition</div></div>
          <div class="stat-item"><div class="stat-item-val">${stats.avg_sentence_length ?? '—'}</div><div class="stat-item-key">avg sent len</div></div>
          <div class="stat-item"><div class="stat-item-val">${stats.special_char_ratio ?? '—'}</div><div class="stat-item-key">special chars</div></div>
        </div>
      </div>

      <div class="result-section">
        <div class="result-section-label" style="color:var(--muted);font-size:.62rem;">
          Pipeline: ${escHtml(d.pipeline || 'Input → LangChain → Ollama → Pydantic → Output')}
        </div>
      </div>

    </div>`;
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

// ── Export Markdown ────────────────────────────────────────────────
function exportMarkdown() {
  fetch('/api/qa').then(r => r.json()).then(data => {
    let md = '# LLM Research Assistant — Interview Q&A\n\n';
    md += '**Architecture:** User Input → REST API → LangChain → Ollama → Pattern Analysis → Pydantic → Output\n\n';
    md += '**Stack:** Python · Flask · LangChain · Ollama · Pydantic · REST APIs · Git\n\n---\n\n';
    data.forEach(qa => {
      md += `## Q${qa.id}. ${qa.question}\n\n${qa.answer}\n\n`;
      md += `**Tags:** ${qa.tags.join(', ')}\n\n---\n\n`;
    });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([md], { type: 'text/markdown' }));
    a.download = 'llm_research_qa.md';
    a.click();
    toast('Exported as Markdown', 'success');
  }).catch(() => toast('Export failed', 'error'));
}
