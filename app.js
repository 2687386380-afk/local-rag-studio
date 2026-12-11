'use strict';

const $ = (id) => document.getElementById(id);

const ALLOWED_EXT = ['.md', '.markdown', '.txt'];
const THEME_KEY = 'rag-theme';
const MAX_COMPARE = 3;
const MIN_COMPARE = 2;

const state = {
  topK: 5,
  mode: 'ollama',
  wBm25: 0.6,
  wTfidf: 0.4,
  presets: {},
  models: [],
  defaults: { num_ctx: 32768, temperature: 0.2, top_p: 0.9, presence_penalty: 0 },
  numCtxRange: [512, 262144],
  temperature: 0.2,
  topP: 0.9,
  statusReady: false,
  docCount: 0,
  chunkSizeDirty: false,
  searchResults: [],
  lastSearch: null,
  citations: [],
  selection: [],
  compareRuns: [],
  lastAsk: null,
  lastChartItems: null,
  docName: null,
  docLines: [],
  docRequestId: 0,
  docHitCursor: -1,
};

const ESCAPES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (ch) => ESCAPES[ch]);
const escapeRegExp = (value) => String(value).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const pad2 = (value) => String(value).padStart(2, '0');
const num = (value, digits = 3) => Number(value || 0).toFixed(digits);
const countMarks = (html) => (html.match(/<mark>/g) || []).length;
const chunkKey = (item) => `${item.doc}:${item.start_line}-${item.end_line}`;
const isTextField = (node) => Boolean(node) && (
  node.tagName === 'TEXTAREA'
  || (node.tagName === 'INPUT' && ['text', 'number', 'search'].includes(node.type))
  || node.isContentEditable === true
);
const hasFiles = (event) => Boolean(event.dataTransfer)
  && Array.from(event.dataTransfer.types || []).includes('Files');

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function snippetOf(text, limit = 160) {
  const flat = String(text || '').replace(/\s+/g, ' ').trim();
  if (flat.length <= limit) return flat;
  const cut = flat.slice(0, limit);
  for (const sep of ['。', '；', '！', '？', '. ']) {
    const pos = cut.lastIndexOf(sep);
    if (pos > limit * 0.4) return cut.slice(0, pos + sep.length).trim();
  }
  return `${cut.trim()}…`;
}

function nowStamp() {
  const now = new Date();
  return `${now.getFullYear()}-${pad2(now.getMonth() + 1)}-${pad2(now.getDate())} ` +
    `${pad2(now.getHours())}:${pad2(now.getMinutes())}`;
}

function fileStamp() {
  const now = new Date();
  return `${now.getFullYear()}${pad2(now.getMonth() + 1)}${pad2(now.getDate())}-` +
    `${pad2(now.getHours())}${pad2(now.getMinutes())}`;
}

function slugify(text) {
  return String(text || '')
    .replace(/[\\/:*?"<>|\s]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 30) || 'note';
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  let data = {};
  try {
    data = await response.json();
  } catch {
    /* 非 JSON 响应，使用默认错误信息 */
  }
  if (!response.ok) {
    const message = data.error || `请求失败（HTTP ${response.status}）`;
    throw new Error(data.hint ? `${message}｜${data.hint}` : message);
  }
  return data;
}

let toastTimer = null;
function hideToast() {
  clearTimeout(toastTimer);
  $('toast').classList.add('hidden');
}

function toast(message) {
  const box = $('toast');
  box.textContent = message;
  box.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(hideToast, 6000);
}

function setBusy(button, busy, idleText) {
  button.disabled = busy;
  button.classList.toggle('is-busy', busy);
  button.textContent = busy ? '处理中…' : idleText;
}

function setEmptyState(box, title, detail, tag = 'p') {
  box.textContent = '';
  const wrap = el(tag, 'empty-state');
  wrap.appendChild(el('b', '', title));
  if (detail) wrap.appendChild(el('span', '', detail));
  box.appendChild(wrap);
}

function renderSearchMeta(chips) {
  $('search-meta').innerHTML = chips
    .map((chip) => {
      const cls = chip.tone ? `meta-chip ${chip.tone}` : 'meta-chip';
      return `<span class="${esc(cls)}">${esc(chip.text)}</span>`;
    })
    .join('');
}

// --------------------------------------------------------------------------
// 主题（深浅色）
// --------------------------------------------------------------------------
function updateThemeButton() {
  const light = document.documentElement.dataset.theme === 'light';
  $('btn-theme').textContent = light ? '深色模式' : '浅色模式';
  $('btn-theme').setAttribute('aria-label', light ? '切换到深色模式' : '切换到浅色模式');
}

function toggleTheme() {
  const next = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
  document.documentElement.dataset.theme = next;
  try {
    localStorage.setItem(THEME_KEY, next);
  } catch {
    /* 隐私模式下忽略持久化失败 */
  }
  updateThemeButton();
}

// --------------------------------------------------------------------------
// 状态与语料
// --------------------------------------------------------------------------
function applyStatus(status) {
  state.docCount = Number(status.doc_count) || 0;
  $('stat-docs').textContent = state.docCount;
  $('stat-chunks').textContent = status.chunk_count;
  $('stat-chunk-size').textContent = `${status.chunk_size} 字符`;
  // 用户正在编辑分块大小时不覆盖输入框，避免「刷新模型」把未提交的值冲掉
  if (!state.chunkSizeDirty) $('chunk-size').value = status.chunk_size;

  state.presets = status.presets || {};
  state.models = (status.ollama && status.ollama.models) || [];
  state.defaults = status.defaults || state.defaults;
  state.numCtxRange = status.num_ctx_range || state.numCtxRange;

  const numCtx = $('num-ctx');
  numCtx.min = state.numCtxRange[0];
  numCtx.max = state.numCtxRange[1];
  if (!state.statusReady) {
    state.statusReady = true;
    state.temperature = state.defaults.temperature;
    state.topP = state.defaults.top_p;
    numCtx.value = state.defaults.num_ctx;
    if (!$('model').value) $('model').value = status.default_model;
  }

  const ollama = $('stat-ollama');
  ollama.classList.remove('ok', 'warn');
  if (status.ollama && status.ollama.online) {
    ollama.textContent = `Ollama 在线 · ${state.models.length} 个模型`;
    ollama.classList.add('ok');
    $('model-hint').textContent = `本机已安装 ${state.models.length} 个模型，可在下拉中选择。`;
  } else {
    ollama.textContent = 'Ollama 离线 · 可用 Mock 模式';
    ollama.classList.add('warn');
    $('model-hint').textContent = '未检测到 Ollama，可切换到离线 Mock 模式；预设参数仍可预先配置。';
  }

  $('model-options').innerHTML = state.models
    .map((name) => `<option value="${esc(name)}"></option>`)
    .join('');

  renderPresets();
  updateParamSummary();
}

function renderPresets() {
  const entries = Object.entries(state.presets);
  $('preset-list').innerHTML = entries.map(([name, params]) => {
    const detail = Object.entries(params).map(([key, value]) => `${key}=${value}`).join(' · ');
    const installed = state.models.includes(name);
    const stateClass = installed ? 'preset-state ok' : 'preset-state warn';
    const stateText = installed ? '已安装' : '未安装';
    return `
      <button type="button" class="preset-btn" data-model="${esc(name)}">
        <span class="preset-name">${esc(name)}</span>
        <span class="${esc(stateClass)}">${esc(stateText)}</span>
        <span class="preset-detail">${esc(detail)}</span>
      </button>`;
  }).join('');
}

function applyPreset(name) {
  const params = state.presets[name];
  if (!params) return;
  $('model').value = name;
  if (Number.isFinite(params.num_ctx)) $('num-ctx').value = params.num_ctx;
  state.temperature = params.temperature ?? state.defaults.temperature;
  state.topP = params.top_p ?? state.defaults.top_p;
  updateParamSummary();
}

function updateParamSummary() {
  $('param-summary').textContent =
    `temperature=${state.temperature} · top_p=${state.topP} · ` +
    `presence_penalty=${state.defaults.presence_penalty}（锁定）`;
}

function currentNumCtx() {
  const value = Number.parseInt($('num-ctx').value, 10);
  if (!Number.isFinite(value)) return state.defaults.num_ctx;
  return Math.min(state.numCtxRange[1], Math.max(state.numCtxRange[0], value));
}

async function loadStatus() {
  applyStatus(await api('/api/status'));
  await loadDocs();
}

async function refreshModels() {
  const button = $('btn-models');
  setBusy(button, true, '刷新');
  try {
    applyStatus(await api('/api/status'));
  } catch (error) {
    toast(error.message);
  } finally {
    setBusy(button, false, '刷新');
  }
}

async function loadDocs() {
  const data = await api('/api/docs');
  const list = $('doc-list');
  if (!data.docs.length) {
    setEmptyState(list, '暂无文档', '拖入 .md / .txt 文件即可入库。', 'li');
    return;
  }
  list.innerHTML = data.docs.map((doc) => {
    const meta = `${doc.chunks} 片段 · ${doc.lines} 行`;
    return `
    <li class="doc-row">
      <button class="doc-open" data-name="${esc(doc.name)}" title="${esc(doc.name)}">${esc(doc.name)}</button>
      <span class="doc-inline-meta">${esc(meta)}</span>
      <button class="doc-del" data-name="${esc(doc.name)}" title="删除该文档" aria-label="删除 ${esc(doc.name)}">✕</button>
    </li>`;
  }).join('');
}

function clearSearchView(title, detail) {
  state.searchResults = [];
  state.lastSearch = null;
  clearSelection();
  renderSearchMeta(title ? [{ text: title, tone: 'warn' }] : []);
  setEmptyState($('search-results'), title || '尚未检索', detail || '输入关键词后按 Enter 或点击「检索」。');
  renderChart([]);
}

function clearAnswerView(message = '尚未提问。') {
  state.citations = [];
  state.lastAsk = null;
  clearSelection();
  const box = $('answer');
  box.textContent = '';
  box.appendChild(el('span', 'placeholder', message));
  $('citation-list').textContent = '';
  $('ask-meta').textContent = '';
}

function clearCompareView() {
  state.compareRuns = [];
  $('compare-meta').textContent = '';
  const box = $('compare-results');
  box.textContent = '';
  box.appendChild(el('p', 'chart-empty', '参数或语料已变更，请重新对比。'));
}

function dropStaleResults(name) {
  if (state.searchResults.some((item) => item.doc === name)) {
    clearSearchView('语料已变更', `「${name}」已删除，请重新检索。`);
  }
  if (state.citations.some((item) => item.doc === name)) {
    clearAnswerView('引用的文档已删除，请重新提问。');
  }
  if (state.compareRuns.some((run) => run.results.some((item) => item.doc === name))) {
    clearCompareView();
  }
}

async function deleteDoc(name) {
  if (!window.confirm(`确定从语料库中删除「${name}」？该文件会从 docs_corpus/ 移除。`)) return;
  try {
    await api(`/api/docs?name=${encodeURIComponent(name)}`, { method: 'DELETE' });
    if (state.docName === name) resetDocPanel();
    dropStaleResults(name);
    await loadStatus();
    toast(`已删除「${name}」`);
  } catch (error) {
    toast(error.message);
  }
}

async function reindex() {
  const size = Number.parseInt($('chunk-size').value, 10);
  if (!Number.isFinite(size) || size < 100 || size > 5000) {
    toast('分块大小需在 100 ~ 5000 字符之间');
    return;
  }
  const button = $('btn-reindex');
  setBusy(button, true, '重建索引');
  try {
    await api('/api/reindex', { method: 'POST', body: JSON.stringify({ chunk_size: size }) });
    state.chunkSizeDirty = false;
    // 分块边界变化后，旧结果的行号区间与高亮全部失效
    clearSearchView('索引已重建', '分块边界已变化，请重新检索。');
    clearAnswerView('索引已重建，原引用的行号区间已失效，请重新提问。');
    clearCompareView();
    if (state.docName) openDoc(state.docName, null, null, []);
    await loadStatus();
    toast(`索引已重建 · 分块 ${size} 字符`);
  } catch (error) {
    toast(error.message);
  } finally {
    setBusy(button, false, '重建索引');
  }
}

function renderUploadResults(results) {
  $('upload-results').innerHTML = results.map((item) => {
    const markClass = item.ok ? 'mark-ok' : 'mark-fail';
    const markText = item.ok ? '✓' : '✕';
    const stateClass = item.ok ? 'upload-state' : 'upload-state fail';
    const stateText = item.ok ? (item.replaced ? '已覆盖' : '已入库') : item.error;
    return `
    <li class="upload-item">
      <span class="${esc(markClass)}">${esc(markText)}</span>
      <span class="upload-name" title="${esc(item.filename)}">${esc(item.filename || '（未命名）')}</span>
      <span class="${esc(stateClass)}">${esc(stateText)}</span>
    </li>`;
  }).join('');
}

async function uploadFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  const status = $('upload-status');
  const pending = [];
  const failures = [];

  status.textContent = `正在读取 ${files.length} 个文件…`;
  for (const file of files) {
    const dot = file.name.lastIndexOf('.');
    const ext = dot >= 0 ? file.name.slice(dot).toLowerCase() : '';
    if (!ALLOWED_EXT.includes(ext)) {
      failures.push({ filename: file.name, ok: false, error: '仅支持 .md / .txt' });
      continue;
    }
    try {
      pending.push({ filename: file.name, content: await file.text() });
    } catch (error) {
      failures.push({ filename: file.name, ok: false, error: `读取失败：${error.message}` });
    }
  }

  let results = failures;
  if (pending.length) {
    status.textContent = `正在入库 ${pending.length} 个文件…`;
    try {
      const data = await api('/api/upload', {
        method: 'POST',
        body: JSON.stringify({ files: pending }),
      });
      results = (data.results || []).concat(failures);
    } catch (error) {
      results = pending
        .map((item) => ({ filename: item.filename, ok: false, error: error.message }))
        .concat(failures);
    }
  }

  renderUploadResults(results);
  const okCount = results.filter((item) => item.ok).length;
  status.textContent = okCount === results.length
    ? `已入库 ${okCount}/${results.length} 个文件`
    : `成功 ${okCount}/${results.length} 个文件，其余见上方原因`;
  await loadStatus();
}

// --------------------------------------------------------------------------
// 高亮与检索
// --------------------------------------------------------------------------
function markTerms(text, terms) {
  const usable = (terms || []).filter(Boolean);
  if (!usable.length) return esc(text);
  const pattern = usable
    .map(escapeRegExp)
    .sort((a, b) => b.length - a.length)
    .join('|');
  const regex = new RegExp(`(${pattern})`, 'gi');
  return String(text)
    .split(regex)
    .map((part, index) => (index % 2 ? `<mark>${esc(part)}</mark>` : esc(part)))
    .join('');
}

function setWeights(value) {
  const bm25 = Math.round(Math.min(1, Math.max(0, Number(value) || 0)) * 100) / 100;
  state.wBm25 = bm25;
  state.wTfidf = Math.round((1 - bm25) * 100) / 100;
  $('w-bm25-label').textContent = state.wBm25.toFixed(2);
  $('w-tfidf-label').textContent = state.wTfidf.toFixed(2);
  $('chart-formula').textContent =
    `${state.wBm25.toFixed(2)} × BM25 归一化 + ${state.wTfidf.toFixed(2)} × TF-IDF 余弦`;
  if (state.compareRuns.length) clearCompareView();
  if (state.lastChartItems) renderChart(state.lastChartItems);
}

function compareCheckHtml(key) {
  return isSelected(key)
    ? `<input type="checkbox" class="compare-check" data-key="${esc(key)}" checked />`
    : `<input type="checkbox" class="compare-check" data-key="${esc(key)}" />`;
}

function resultCard(item, index, source) {
  const key = chunkKey(item);
  const rankText = `[${index + 1}]`;
  const linesText = `第 ${item.start_line}-${item.end_line} 行`;
  const titleHtml = item.title ? `<div class="result-title">${esc(item.title)}</div>` : '';
  const terms = (item.matched_terms || [])
    .map((term) => `<span class="chip">${esc(term)}</span>`)
    .join('');
  const highlights = item.highlights && item.highlights.length ? item.highlights : item.matched_terms;
  const marked = markTerms(item.text, highlights);
  const hitsText = `命中 ${countMarks(marked)}`;
  return `
    <article class="result-card" data-src="${esc(source)}" data-idx="${esc(index)}" data-key="${esc(key)}"
             tabindex="0" role="button" aria-label="查看片段 ${esc(index + 1)} 的原文出处">
      <div class="result-head">
        <button type="button" class="cite-jump" data-src="${esc(source)}" data-idx="${esc(index)}"
                title="点击定位原文并高亮命中段落">
          <span class="badge-rank">${esc(rankText)}</span>
          <span class="result-doc" title="${esc(item.doc)}">${esc(item.doc)}</span>
          <span class="result-lines">${esc(linesText)}</span>
        </button>
        <span class="result-hits" title="片段内命中高亮次数">${esc(hitsText)}</span>
        <span class="result-score" title="混合得分">${esc(num(item.score))}</span>
      </div>
      ${titleHtml}
      <p class="result-snippet">${marked}</p>
      <pre class="result-full">${marked}</pre>
      <div class="result-foot">
        <div class="chips">${terms}</div>
        <label class="compare-pick">${compareCheckHtml(key)}<span>加入对比</span></label>
        <button type="button" class="btn btn-ghost btn-xs result-expand" aria-expanded="false">展开片段</button>
      </div>
    </article>`;
}

function toggleExpand(button) {
  const card = button.closest('.result-card');
  if (!card) return;
  const expanded = button.getAttribute('aria-expanded') !== 'true';
  button.setAttribute('aria-expanded', String(expanded));
  button.textContent = expanded ? '收起片段' : '展开片段';
  card.classList.toggle('is-expanded', expanded);
}

async function doSearch() {
  const input = $('search-input');
  const query = input.value.trim();
  if (!query) {
    renderSearchMeta([{ text: '请输入检索关键词', tone: 'warn' }]);
    input.focus();
    return;
  }
  if (state.statusReady && !state.docCount) {
    clearSearchView('语料库为空', '请先在左侧「语料库」上传 .md / .txt 文档，再进行检索。');
    return;
  }
  const button = $('btn-search');
  setBusy(button, true, '检索');
  try {
    const data = await api('/api/search', {
      method: 'POST',
      body: JSON.stringify({
        query,
        top_k: state.topK,
        w_bm25: state.wBm25,
        w_tfidf: state.wTfidf,
      }),
    });
    state.searchResults = data.results;
    state.lastSearch = {
      query,
      results: data.results,
      top_k: data.top_k,
      weights: data.weights,
      took_ms: data.took_ms,
      chunk_size: $('chunk-size').value,
    };
    clearSelection();
    if (data.results.length) {
      renderSearchMeta([
        { text: `命中 ${data.results.length} 个片段`, tone: 'ok' },
        { text: `耗时 ${data.took_ms} ms` },
        { text: `BM25 ${state.wBm25.toFixed(2)} / TF-IDF ${state.wTfidf.toFixed(2)}` },
      ]);
      $('search-results').innerHTML = data.results
        .map((item, index) => resultCard(item, index, 'search'))
        .join('');
    } else {
      renderSearchMeta([
        { text: '未命中任何片段', tone: 'warn' },
        { text: `耗时 ${data.took_ms} ms` },
      ]);
      setEmptyState($('search-results'), '未命中任何片段', '换个关键词，或确认文档中确实包含相关内容。');
    }
    renderChart(data.results);
  } catch (error) {
    toast(error.message);
  } finally {
    setBusy(button, false, '检索');
  }
}

// --------------------------------------------------------------------------
// 问答
// --------------------------------------------------------------------------
const CITATION_RE = /\[\s*(\d+)\s*\]/g;

function appendAnswerNodes(parent, paragraph, valid) {
  const pattern = new RegExp(CITATION_RE.source, 'g');
  let cursor = 0;
  let match = pattern.exec(paragraph);
  while (match !== null) {
    if (match.index > cursor) {
      parent.appendChild(document.createTextNode(paragraph.slice(cursor, match.index)));
    }
    const index = Number(match[1]);
    if (valid.has(index)) {
      const sup = el('sup', 'citation', `[${index}]`);
      sup.dataset.src = 'citation';
      sup.dataset.idx = String(index - 1);
      parent.appendChild(sup);
    } else {
      parent.appendChild(document.createTextNode(match[0]));
    }
    cursor = pattern.lastIndex;
    match = pattern.exec(paragraph);
  }
  if (cursor < paragraph.length) {
    parent.appendChild(document.createTextNode(paragraph.slice(cursor)));
  }
}

function renderAnswer(data) {
  state.citations = data.citations || [];
  clearSelection();
  const valid = new Set(state.citations.map((_, index) => index + 1));
  const box = $('answer');
  box.textContent = '';
  const text = String(data.answer || '').trim();
  if (!text) {
    box.appendChild(el('span', 'placeholder', '（模型未返回内容）'));
  } else {
    text.split(/\n{2,}/).forEach((paragraph) => {
      const node = el('p');
      appendAnswerNodes(node, paragraph, valid);
      box.appendChild(node);
    });
  }

  const modeText = data.mode === 'mock' ? '离线 Mock' : `Ollama · ${data.model || '未知模型'}`;
  const countText = `引用 ${state.citations.length} 条`;
  const tookText = `耗时 ${data.took_ms} ms`;
  $('ask-meta').innerHTML =
    `<span class="meta-chip">${esc(modeText)}</span>` +
    `<span class="meta-chip">${esc(countText)}</span>` +
    `<span class="meta-chip">${esc(tookText)}</span>`;

  $('citation-list').innerHTML = state.citations.map((item, index) => {
    const key = chunkKey(item);
    const rankText = `[${index + 1}]`;
    const linesText = `第 ${item.start_line}-${item.end_line} 行`;
    return `
    <li class="citation-row" data-src="citation" data-idx="${esc(index)}" data-key="${esc(key)}"
        tabindex="0" role="button" aria-label="查看引用 ${esc(index + 1)} 的原文出处">
      <span class="rank">${esc(rankText)}</span>
      <span class="src" title="${esc(item.doc)}">${esc(item.doc)}</span>
      <span class="lines">${esc(linesText)}</span>
      <span class="score">${esc(num(item.score))}</span>
      <label class="compare-pick">${compareCheckHtml(key)}<span>对比</span></label>
    </li>`;
  }).join('');
}

async function doAsk() {
  const input = $('ask-input');
  const question = input.value.trim();
  if (!question) {
    $('ask-meta').textContent = '请输入问题';
    input.focus();
    return;
  }
  if (state.statusReady && !state.docCount) {
    clearAnswerView('语料库为空，请先上传文档后再提问。');
    return;
  }
  const button = $('btn-ask');
  setBusy(button, true, '提问');
  $('ask-meta').textContent = state.mode === 'mock' ? '正在拼接检索片段…' : '正在请求 Ollama…';
  try {
    const data = await api('/api/ask', {
      method: 'POST',
      body: JSON.stringify({
        question,
        top_k: state.topK,
        mode: state.mode,
        model: $('model').value.trim(),
        num_ctx: currentNumCtx(),
        temperature: state.temperature,
        top_p: state.topP,
        w_bm25: state.wBm25,
        w_tfidf: state.wTfidf,
      }),
    });
    state.lastAsk = data;
    renderAnswer(data);
    renderChart(data.citations);
  } catch (error) {
    $('ask-meta').textContent = '提问失败';
    toast(error.message);
  } finally {
    setBusy(button, false, '提问');
  }
}

// --------------------------------------------------------------------------
// 研究笔记导出（Markdown 下载 / 剪贴板）
// --------------------------------------------------------------------------
function citationMarkdown(item, index) {
  const lines = [
    `### [${index + 1}] ${item.doc} · 第 ${item.start_line}-${item.end_line} 行`,
    '',
    `- 来源文件：${item.doc}`,
  ];
  if (item.title) lines.push(`- 章节标题：${item.title}`);
  lines.push(`- 片段摘要：${snippetOf(item.text)}`);
  lines.push(
    `- 得分：${num(item.score, 4)}（BM25 归一化 ${num(item.bm25_norm, 4)} · TF-IDF 余弦 ${num(item.tfidf, 4)}）`,
    '',
  );
  for (const line of String(item.text || '').split('\n')) {
    lines.push(`> ${line}`.trimEnd());
  }
  lines.push('');
  return lines;
}

function buildSearchNote(data) {
  const weights = data.weights || { bm25: state.wBm25, tfidf: state.wTfidf };
  const lines = [
    `# 检索研究笔记：${data.query}`,
    '',
    '> 由「本地 RAG 检索与溯源工作台」导出',
    '',
    `- 导出时间：${nowStamp()}`,
    `- 检索参数：Top-K=${data.top_k ?? state.topK} · 分块=${data.chunk_size ?? $('chunk-size').value} 字符 · ` +
      `权重 BM25 ${num(weights.bm25, 2)} / TF-IDF ${num(weights.tfidf, 2)}`,
    `- 命中片段：${data.results.length} 个 · 耗时 ${data.took_ms} ms`,
    '',
    '## 命中片段与来源引用',
    '',
  ];
  data.results.forEach((item, index) => lines.push(...citationMarkdown(item, index)));
  return lines.join('\n');
}

function buildAskNote(data) {
  const params = data.params || state.defaults;
  const weights = data.weights || { bm25: state.wBm25, tfidf: state.wTfidf };
  const lines = [
    `# ${data.question}`,
    '',
    '> 由「本地 RAG 检索与溯源工作台」导出',
    '',
    `- 导出时间：${nowStamp()}`,
  ];
  if (data.mode === 'mock') {
    lines.push('- 问答模式：离线 Mock（未调用 Ollama）');
  } else {
    lines.push(`- 问答模式：Ollama · 模型：${data.model}`);
    lines.push(
      `- 生成参数：num_ctx=${params.num_ctx} · temperature=${params.temperature} · ` +
      `top_p=${params.top_p} · presence_penalty=${params.presence_penalty}`,
    );
  }
  lines.push(
    `- 检索参数：Top-K=${data.top_k ?? state.topK} · 分块=${data.chunk_size ?? $('chunk-size').value} 字符 · ` +
    `权重 BM25 ${num(weights.bm25, 2)} / TF-IDF ${num(weights.tfidf, 2)}`,
    `- 耗时：${data.took_ms} ms`,
    '',
    '## 回答',
    '',
    String(data.answer || '').trim(),
    '',
    '## 引用出处',
    '',
  );
  (data.citations || []).forEach((item, index) => lines.push(...citationMarkdown(item, index)));
  return lines.join('\n');
}

function currentNote(kind) {
  if (kind === 'ask') {
    return state.lastAsk ? { title: state.lastAsk.question, text: buildAskNote(state.lastAsk) } : null;
  }
  return state.lastSearch ? { title: state.lastSearch.query, text: buildSearchNote(state.lastSearch) } : null;
}

function downloadText(filename, text) {
  const blob = new Blob([text], { type: 'text/markdown;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function exportNote(kind) {
  const note = currentNote(kind);
  if (!note) {
    toast(kind === 'ask' ? '请先提问，生成答案后再导出笔记' : '请先检索，命中片段后再导出笔记');
    return;
  }
  downloadText(`rag-note-${slugify(note.title)}-${fileStamp()}.md`, note.text);
  toast('已导出 Markdown 笔记（.md）');
}

async function writeClipboard(text) {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      /* 非安全上下文或权限被拒，回退到选区复制 */
    }
  }
  const area = document.createElement('textarea');
  area.value = text;
  area.setAttribute('readonly', '');
  area.className = 'clipboard-fallback';
  document.body.appendChild(area);
  area.select();
  let copied = false;
  try {
    copied = document.execCommand('copy');
  } catch {
    copied = false;
  }
  area.remove();
  return copied;
}

async function copyNote(kind) {
  const note = currentNote(kind);
  if (!note) {
    toast(kind === 'ask' ? '请先提问，生成答案后再复制笔记' : '请先检索，命中片段后再复制笔记');
    return;
  }
  const copied = await writeClipboard(note.text);
  toast(copied ? '已复制 Markdown 到剪贴板，可直接粘贴到 Notion' : '浏览器拒绝了剪贴板写入，请改用「导出」下载 .md');
}

// --------------------------------------------------------------------------
// 多片段并排对比
// --------------------------------------------------------------------------
function isSelected(key) {
  return state.selection.some((entry) => entry.key === key);
}

function syncCompareChecks() {
  document.querySelectorAll('.compare-check').forEach((box) => {
    box.checked = isSelected(box.dataset.key);
  });
}

function renderCompareBar() {
  const count = state.selection.length;
  $('compare-bar').hidden = count === 0;
  $('compare-status').textContent = count < MIN_COMPARE
    ? `已选 ${count}/${MAX_COMPARE} 个片段（至少 ${MIN_COMPARE} 个）`
    : `已选 ${count}/${MAX_COMPARE} 个片段`;
  $('btn-compare-open').disabled = count < MIN_COMPARE;
}

function toggleSelection(item) {
  const key = chunkKey(item);
  const index = state.selection.findIndex((entry) => entry.key === key);
  if (index >= 0) {
    state.selection.splice(index, 1);
  } else if (state.selection.length >= MAX_COMPARE) {
    toast(`最多同时对比 ${MAX_COMPARE} 个片段`);
  } else {
    state.selection.push({ key, item });
  }
  syncCompareChecks();
  renderCompareBar();
}

function clearSelection() {
  state.selection = [];
  syncCompareChecks();
  renderCompareBar();
}

function compareTermSets(items) {
  const sets = items.map((item) => new Set(item.matched_terms || []));
  const shared = sets.length ? [...sets[0]].filter((term) => sets.every((set) => set.has(term))) : [];
  const uniques = sets.map((set) => [...set].filter((term) => !shared.includes(term)));
  return { shared, uniques };
}

function renderCompareColumns() {
  const box = $('compare-columns');
  box.textContent = '';
  const items = state.selection.map((entry) => entry.item);
  const { shared, uniques } = compareTermSets(items);
  items.forEach((item, index) => {
    const col = el('section', 'compare-col');
    const head = el('header', 'compare-col-head');
    head.appendChild(el('span', 'badge-rank', `[${index + 1}]`));
    head.appendChild(el('span', 'compare-doc', item.doc));
    head.appendChild(el('span', 'compare-lines', `第 ${item.start_line}-${item.end_line} 行`));
    col.appendChild(head);
    if (item.title) col.appendChild(el('div', 'compare-title', item.title));
    col.appendChild(el('div', 'compare-score',
      `得分 ${num(item.score, 4)} · BM25 ${num(item.bm25_norm, 3)} · TF-IDF ${num(item.tfidf, 3)}`));
    col.appendChild(el('div', 'compare-shared',
      shared.length ? `共同命中词：${shared.join('、')}` : '共同命中词：无'));
    col.appendChild(el('div', 'compare-unique',
      uniques[index].length ? `独有关键词：${uniques[index].join('、')}` : '独有关键词：无'));
    const body = el('pre', 'compare-text');
    body.textContent = String(item.text || '');
    col.appendChild(body);
    const actions = el('div', 'compare-actions');
    const trace = el('button', 'btn btn-ghost btn-xs', '定位原文');
    trace.type = 'button';
    trace.addEventListener('click', () => {
      closeCompare();
      traceItem(item, null);
    });
    const remove = el('button', 'btn btn-ghost btn-xs', '移出对比');
    remove.type = 'button';
    remove.addEventListener('click', () => {
      toggleSelection(item);
      if (state.selection.length < MIN_COMPARE) closeCompare();
      else renderCompareColumns();
    });
    actions.appendChild(trace);
    actions.appendChild(remove);
    col.appendChild(actions);
    box.appendChild(col);
  });
  $('compare-count').textContent = `${items.length} 个片段 · 对比同一概念在不同文档中的论述差异`;
}

function openCompare() {
  if (state.selection.length < MIN_COMPARE) {
    toast(`请至少勾选 ${MIN_COMPARE} 个片段后再对比`);
    return;
  }
  renderCompareColumns();
  const dialog = $('compare-dialog');
  if (typeof dialog.showModal === 'function') dialog.showModal();
  else dialog.setAttribute('open', '');
}

function closeCompare() {
  const dialog = $('compare-dialog');
  if (typeof dialog.close === 'function' && dialog.open) dialog.close();
  else dialog.removeAttribute('open');
}

// --------------------------------------------------------------------------
// 检索参数对比
// --------------------------------------------------------------------------
async function runCompare() {
  const input = $('compare-input');
  const query = input.value.trim();
  if (!query) {
    $('compare-meta').textContent = '请输入用于对比的测试问题';
    input.focus();
    return;
  }
  if (state.statusReady && !state.docCount) {
    clearCompareView();
    $('compare-meta').textContent = '语料库为空，请先上传文档';
    return;
  }
  const button = $('btn-compare');
  setBusy(button, true, '对比');
  const configs = [
    { key: 'current', label: `当前权重 ${state.wBm25.toFixed(2)} / ${state.wTfidf.toFixed(2)}`, w_bm25: state.wBm25, w_tfidf: state.wTfidf },
    { key: 'bm25', label: '纯 BM25 1.00 / 0.00', w_bm25: 1, w_tfidf: 0 },
    { key: 'tfidf', label: '纯 TF-IDF 0.00 / 1.00', w_bm25: 0, w_tfidf: 1 },
  ];
  try {
    const runs = [];
    for (const config of configs) {
      const data = await api('/api/search', {
        method: 'POST',
        body: JSON.stringify({ query, top_k: state.topK, w_bm25: config.w_bm25, w_tfidf: config.w_tfidf }),
      });
      runs.push({ ...config, results: data.results, took_ms: data.took_ms });
    }
    state.compareRuns = runs;
    renderCompare(runs);
  } catch (error) {
    toast(error.message);
  } finally {
    setBusy(button, false, '对比');
  }
}

function renderCompare(runs) {
  const base = runs[0];
  const box = $('compare-results');
  box.textContent = '';
  if (!base.results.length) {
    $('compare-meta').textContent = '';
    box.appendChild(el('p', 'chart-empty', '未命中任何片段，换个问题试试。'));
    return;
  }
  const baseKeys = new Set(base.results.map(chunkKey));
  const overlap = (run) => run.results.filter((item) => baseKeys.has(chunkKey(item))).length;

  $('compare-meta').textContent =
    runs.map((run) => `${run.label}：${run.took_ms} ms`).join(' · ') +
    ` · 与当前权重 Top-${base.results.length} 重合：纯 BM25 ${overlap(runs[1])} · 纯 TF-IDF ${overlap(runs[2])}` +
    '（琥珀色表示该名次的命中与当前权重不同）';

  const table = el('table', 'compare-table');
  const headRow = el('tr');
  headRow.appendChild(el('th'));
  runs.forEach((run) => headRow.appendChild(el('th', '', run.label)));
  const thead = el('thead');
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = el('tbody');
  for (let index = 0; index < state.topK; index += 1) {
    const baseItem = base.results[index];
    const row = el('tr');
    row.appendChild(el('td', 'compare-rank', `[${index + 1}]`));
    runs.forEach((run) => {
      const cell = el('td');
      const item = run.results[index];
      if (!item) {
        cell.appendChild(el('span', 'compare-empty', '—'));
      } else {
        const differs = run !== base && (!baseItem || chunkKey(item) !== chunkKey(baseItem));
        const button = el('button', `compare-cell${differs ? ' diff' : ''}`);
        button.type = 'button';
        button.dataset.run = run.key;
        button.dataset.idx = String(index);
        button.appendChild(el('div', 'cell-doc', item.doc));
        button.appendChild(el('div', 'cell-meta',
          `第 ${item.start_line}-${item.end_line} 行 · ${num(item.score)}${differs ? ' · 差异' : ''}`));
        cell.appendChild(button);
      }
      row.appendChild(cell);
    });
    tbody.appendChild(row);
  }
  table.appendChild(tbody);
  box.appendChild(table);
}

// --------------------------------------------------------------------------
// 原文面板与溯源
// --------------------------------------------------------------------------
function resetDocPanel() {
  state.docRequestId += 1;
  state.docName = null;
  state.docLines = [];
  state.docHitCursor = -1;
  const title = $('doc-title');
  title.textContent = '未选择片段';
  title.removeAttribute('title');
  $('doc-meta').textContent = '';
  renderTraceBanner(null, 0);
  setEmptyState(
    $('doc-view'),
    '未选择片段',
    '点击检索结果、引用列表或答案中的角标 [1]、[2]，此处会自动定位并高亮对应的原文段落。',
  );
}

function renderTraceBanner(item, hits) {
  const banner = $('doc-trace');
  if (!item) {
    banner.hidden = true;
    $('doc-trace-label').textContent = '';
    return;
  }
  const title = item.title ? ` · ${item.title}` : '';
  $('doc-trace-label').textContent =
    `已定位原文：${item.doc} 第 ${item.start_line}-${item.end_line} 行${title} · 命中 ${hits} 处`;
  $('btn-next-hit').disabled = hits === 0;
  banner.hidden = false;
}

function gotoNextHit() {
  const marks = Array.from($('doc-view').querySelectorAll('.doc-line.hl mark'));
  if (!marks.length) return;
  state.docHitCursor = (state.docHitCursor + 1) % marks.length;
  marks.forEach((node) => node.classList.remove('is-current'));
  const target = marks[state.docHitCursor];
  target.classList.add('is-current');
  target.scrollIntoView({ block: 'center', behavior: 'smooth' });
}

async function openDoc(name, startLine, endLine, terms, item = null) {
  const requestId = (state.docRequestId += 1);
  const located = Number.isInteger(startLine) && Number.isInteger(endLine);
  const rangeText = located ? ` · 定位第 ${startLine}-${endLine} 行` : '';
  try {
    if (state.docName !== name) {
      const data = await api(`/api/doc?name=${encodeURIComponent(name)}`);
      if (requestId !== state.docRequestId) return; // 已被更新的请求取代
      state.docName = name;
      state.docLines = data.lines;
      const title = $('doc-title');
      title.textContent = name;
      title.title = name;
    }
    renderDocLines(startLine, endLine, terms);
    const view = $('doc-view');
    const hits = located ? view.querySelectorAll('mark').length : 0;
    const rangeHits = located ? view.querySelectorAll('.doc-line.hl mark').length : 0;
    $('doc-meta').textContent =
      `共 ${state.docLines.length} 行${rangeText}${hits ? ` · 命中 ${hits} 处` : ''}`;
    renderTraceBanner(item, rangeHits);
  } catch (error) {
    toast(error.message);
  }
}

function renderDocLines(startLine, endLine, terms) {
  let hitMarked = false;
  const rows = state.docLines.map((line, index) => {
    const lineNo = index + 1;
    const highlighted = Number.isInteger(startLine) && lineNo >= startLine && lineNo <= endLine;
    const content = markTerms(line, terms) || ' '; // 已转义，可安全拼接
    const isHit = highlighted && !hitMarked && content.includes('<mark>');
    if (isHit) hitMarked = true;
    const cls = highlighted ? (isHit ? 'doc-line hl is-hit' : 'doc-line hl') : 'doc-line';
    return `<div class="${esc(cls)}"><span class="ln">${esc(lineNo)}</span>` +
      `<span class="tx">${content}</span></div>`;
  });
  const view = $('doc-view');
  view.innerHTML = rows.join('');
  state.docHitCursor = -1;
  if (!Number.isInteger(startLine)) {
    view.scrollTop = 0;
    return;
  }
  const target = view.querySelector('.doc-line.is-hit') || view.querySelector('.doc-line.hl');
  if (target) target.scrollIntoView({ block: 'center', behavior: 'smooth' });
}

function traceItem(item, element) {
  if (!item) return;
  document.querySelectorAll('.is-active').forEach((node) => node.classList.remove('is-active'));
  if (element) element.classList.add('is-active');
  openDoc(item.doc, item.start_line, item.end_line, item.highlights || item.matched_terms, item);
}

function showItem(source, index, element) {
  const item = (source === 'search' ? state.searchResults : state.citations)[index];
  traceItem(item, element);
}

// --------------------------------------------------------------------------
// 得分分布图（手写 DOM 条形图，零外部依赖）
// --------------------------------------------------------------------------
function shortName(name) {
  const text = String(name || '');
  return text.length > 16 ? `${text.slice(0, 14)}…` : text;
}

function renderChart(items) {
  const list = items && items.length ? items : [];
  state.lastChartItems = list.length ? list : null;
  const box = $('score-chart');
  if (!list.length) {
    box.textContent = '';
    box.appendChild(el('p', 'chart-empty', '检索后此处展示每个片段的得分构成（BM25 + TF-IDF）。'));
    return;
  }
  const rows = list.map((item) => {
    const bm25 = state.wBm25 * Number(item.bm25_norm || 0);
    const tfidf = state.wTfidf * Number(item.tfidf || 0);
    return { item, bm25, tfidf, total: bm25 + tfidf };
  });
  const maxTotal = Math.max(...rows.map((row) => row.total), 0.0001);

  const html = rows.map((row, index) => {
    const { item, bm25, tfidf, total } = row;
    const bm25Width = (bm25 / maxTotal) * 100;
    const tfidfWidth = (tfidf / maxTotal) * 100;
    const share = total > 0 ? Math.round((bm25 / total) * 100) : 0;
    const shareText = total > 0
      ? `BM25 ${share}% · TF-IDF ${100 - share}%`
      : '当前权重下无贡献';
    const tip = `${item.doc} 第 ${item.start_line}-${item.end_line} 行 · 总分 ${num(item.score, 4)}` +
      ` · BM25 ${num(item.bm25)}（归一化 ${num(item.bm25_norm)}） · TF-IDF ${num(item.tfidf)}`;
    const rankText = `[${index + 1}]`;
    const totalText = total.toFixed(3);
    const bm25Style = `width:${bm25Width.toFixed(2)}%`;
    const tfidfStyle = `width:${tfidfWidth.toFixed(2)}%`;
    const bm25Seg = bm25Width > 0
      ? `<span class="chart-seg seg-bm25" style="${esc(bm25Style)}"></span>`
      : '';
    const tfidfSeg = tfidfWidth > 0
      ? `<span class="chart-seg seg-tfidf" style="${esc(tfidfStyle)}"></span>`
      : '';
    return `
      <div class="chart-row" title="${esc(tip)}">
        <span class="chart-label"><b class="chart-rank">${esc(rankText)}</b>${esc(shortName(item.doc))}</span>
        <span class="chart-track">${bm25Seg}${tfidfSeg}</span>
        <span class="chart-score">${esc(num(item.score))}</span>
        <span class="chart-sub">${esc(shareText)} · 合计 ${esc(totalText)}</span>
      </div>`;
  }).join('');

  box.innerHTML = `
    <div class="chart-legend">
      <span><i class="swatch seg-bm25"></i>BM25 贡献</span>
      <span><i class="swatch seg-tfidf"></i>TF-IDF 贡献</span>
      <span class="chart-note">条长按本组最高合计归一</span>
    </div>
    ${html}`;
}

// --------------------------------------------------------------------------
// 事件绑定
// --------------------------------------------------------------------------
function bindEvents() {
  updateThemeButton();
  $('btn-theme').addEventListener('click', toggleTheme);
  $('toast').addEventListener('click', hideToast);

  let searchTimer = null;
  const scheduleSearch = () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      if ($('search-input').value.trim()) doSearch();
    }, 250);
  };

  $('topk').addEventListener('input', (event) => {
    state.topK = Number(event.target.value);
    $('topk-label').textContent = state.topK;
    if (state.compareRuns.length) clearCompareView();
    scheduleSearch();
  });

  $('w-bm25').addEventListener('input', (event) => {
    setWeights(event.target.value);
    scheduleSearch();
  });

  $('btn-search').addEventListener('click', doSearch);
  $('search-input').addEventListener('keydown', (event) => {
    if (event.key === 'Enter') doSearch();
  });

  $('btn-ask').addEventListener('click', doAsk);
  $('ask-input').addEventListener('keydown', (event) => {
    if (event.key === 'Enter') doAsk();
  });

  $('btn-export-search').addEventListener('click', () => exportNote('search'));
  $('btn-copy-search').addEventListener('click', () => copyNote('search'));
  $('btn-export').addEventListener('click', () => exportNote('ask'));
  $('btn-copy-ask').addEventListener('click', () => copyNote('ask'));

  $('btn-compare-open').addEventListener('click', openCompare);
  $('btn-compare-clear').addEventListener('click', clearSelection);
  $('btn-compare-close').addEventListener('click', closeCompare);
  $('btn-next-hit').addEventListener('click', gotoNextHit);
  $('compare-dialog').addEventListener('click', (event) => {
    if (event.target === $('compare-dialog')) closeCompare();
  });

  const pickForCompare = (event, source) => {
    const box = event.target.closest('.compare-check');
    if (!box) return;
    const holder = box.closest('.result-card, .citation-row');
    const list = source === 'search' ? state.searchResults : state.citations;
    const item = holder ? list[Number(holder.dataset.idx)] : null;
    if (item) toggleSelection(item);
  };
  $('search-results').addEventListener('change', (event) => pickForCompare(event, 'search'));
  $('citation-list').addEventListener('change', (event) => pickForCompare(event, 'citation'));

  $('chunk-size').addEventListener('input', () => {
    state.chunkSizeDirty = true;
  });
  $('btn-reindex').addEventListener('click', reindex);
  $('btn-models').addEventListener('click', refreshModels);
  $('num-ctx').addEventListener('change', () => {
    $('num-ctx').value = currentNumCtx();
  });

  $('preset-list').addEventListener('click', (event) => {
    const button = event.target.closest('.preset-btn');
    if (button) applyPreset(button.dataset.model);
  });

  document.querySelectorAll('input[name="mode"]').forEach((radio) => {
    radio.addEventListener('change', (event) => {
      state.mode = event.target.value;
      const mock = state.mode === 'mock';
      ['model', 'num-ctx'].forEach((id) => {
        $(id).disabled = mock;
        $(id).classList.toggle('is-busy', mock);
      });
    });
  });

  $('btn-compare').addEventListener('click', runCompare);
  $('compare-input').addEventListener('keydown', (event) => {
    if (event.key === 'Enter') runCompare();
  });
  $('compare-results').addEventListener('click', (event) => {
    const cell = event.target.closest('.compare-cell');
    if (!cell) return;
    const run = state.compareRuns.find((item) => item.key === cell.dataset.run);
    const item = run && run.results[Number(cell.dataset.idx)];
    if (item) traceItem(item, null);
  });

  const dropzone = $('dropzone');
  const fileInput = $('file-input');
  let dragDepth = 0;
  dropzone.addEventListener('click', (event) => {
    if (event.target === fileInput) return; // 程序化 input.click() 的冒泡不再触发递归
    fileInput.click();
  });
  dropzone.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener('change', (event) => {
    uploadFiles(event.target.files);
    fileInput.value = '';
  });
  dropzone.addEventListener('dragenter', (event) => {
    event.preventDefault();
    dragDepth += 1;
    dropzone.classList.add('drop-active');
  });
  dropzone.addEventListener('dragover', (event) => {
    event.preventDefault();
  });
  dropzone.addEventListener('dragleave', (event) => {
    event.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) dropzone.classList.remove('drop-active');
  });
  dropzone.addEventListener('drop', (event) => {
    event.preventDefault();
    dragDepth = 0;
    dropzone.classList.remove('drop-active');
    uploadFiles(event.dataTransfer ? event.dataTransfer.files : null);
  });
  // 拖到投放区之外时阻止浏览器直接打开本地文件
  ['dragover', 'drop'].forEach((type) => {
    window.addEventListener(type, (event) => {
      if (hasFiles(event) && !(event.target instanceof Element && event.target.closest('#dropzone'))) {
        event.preventDefault();
      }
    });
  });

  $('doc-list').addEventListener('click', (event) => {
    const open = event.target.closest('.doc-open');
    if (open) {
      openDoc(open.dataset.name, null, null, []);
      return;
    }
    const remove = event.target.closest('.doc-del');
    if (remove) deleteDoc(remove.dataset.name);
  });

  $('search-results').addEventListener('click', (event) => {
    if (event.target.closest('.compare-pick')) return; // 勾选对比不触发溯源
    const jump = event.target.closest('.cite-jump');
    if (jump) {
      showItem(jump.dataset.src, Number(jump.dataset.idx), jump.closest('.result-card'));
      return;
    }
    const expand = event.target.closest('.result-expand');
    if (expand) {
      toggleExpand(expand);
      return;
    }
    const card = event.target.closest('.result-card');
    if (!card) return;
    if (window.getSelection && String(window.getSelection()).length) return; // 正在划词复制
    showItem(card.dataset.src, Number(card.dataset.idx), card);
  });
  $('search-results').addEventListener('keydown', (event) => {
    if (event.key !== 'Enter' && event.key !== ' ') return;
    const card = event.target.closest('.result-card');
    if (card && event.target === card) {
      event.preventDefault();
      showItem(card.dataset.src, Number(card.dataset.idx), card);
    }
  });

  $('citation-list').addEventListener('click', (event) => {
    if (event.target.closest('.compare-pick')) return; // 勾选对比不触发溯源
    const row = event.target.closest('.citation-row');
    if (row) showItem(row.dataset.src, Number(row.dataset.idx), row);
  });
  $('citation-list').addEventListener('keydown', (event) => {
    if (event.key !== 'Enter' && event.key !== ' ') return;
    const row = event.target.closest('.citation-row');
    if (row && event.target === row) {
      event.preventDefault();
      showItem(row.dataset.src, Number(row.dataset.idx), row);
    }
  });

  $('answer').addEventListener('click', (event) => {
    const cite = event.target.closest('.citation');
    if (cite) showItem(cite.dataset.src, Number(cite.dataset.idx), cite);
  });

  document.addEventListener('keydown', (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.key === '/' && !isTextField(event.target)) {
      event.preventDefault();
      const input = $('search-input');
      input.focus();
      input.select();
      return;
    }
    if (event.key === 'Escape') {
      if (!$('toast').classList.contains('hidden')) {
        hideToast();
        return;
      }
      const active = document.activeElement;
      if (!isTextField(active)) {
        if (active && active !== document.body && typeof active.blur === 'function') active.blur();
        return;
      }
      if (active.value) {
        active.value = '';
        active.dispatchEvent(new Event('input', { bubbles: true }));
      } else {
        active.blur();
      }
    }
  });
}

document.addEventListener('DOMContentLoaded', () => {
  bindEvents();
  setWeights($('w-bm25').value);
  renderCompareBar();
  loadStatus().catch((error) => toast(error.message));
});
