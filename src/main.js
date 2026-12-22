// GLASSBOX-LM — Interactive Transformer & Mechanistic Interpretability Studio Controller.
import { CharTokenizer } from './core/tokenizer.js';
import { TransformerLM, klDivergence, softmaxWithTemperature } from './core/transformer.js';
import { CORPORA } from './data/corpora.js';
import {
  HEAD_COLORS,
  drawAttentionXRay,
  drawEmbeddingPCA,
  drawWeightHeatmap,
  drawLossChart,
  drawMlpNeurons,
} from './ui/visualizers.js';

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

const DEFAULT_ARCH = {
  blockSize: 40,
  dModel: 40,
  nHeads: 4,
  nLayers: 2,
  dFF: 112,
};

const app = {
  model: null,
  tokenizer: null,
  corpusId: 'code',
  corpusText: CORPORA.code.text,
  training: false,
  streaming: false,
  streamTimer: null,
  xrayView: 'arcs',
  layer: 0,
  headFilter: -1,
  selectedToken: -1,
  hoverCell: null,
  lastLayout: null,
  temp: 0.7,
  topP: 0.92,
  activeTab: 'loss',
  weightName: 'L0.attn.wqkv',
  lossHistory: [],
  evoFeed: [],
  pca: null,
  lastInspect: null,
  causalScores: null, // Map<"L:H", klNats> populated by Causal Scan
  worker: null,
};

// ---------------------------------------------------------------------------
// Accessible Toast & Roving Tabindex Fallback (Modern Web Guidance)
// ---------------------------------------------------------------------------
let toastTimer, lastToast = '';
function announce(msg) {
  clearTimeout(toastTimer);
  const out = msg === lastToast ? msg + '\u00A0' : msg;
  lastToast = out;
  const el = $('#status');
  el.textContent = '';
  requestAnimationFrame(() => {
    el.textContent = out;
    document.body.classList.add('has-toast');
  });
  toastTimer = setTimeout(() => {
    document.body.classList.remove('has-toast');
    el.textContent = '';
  }, 2400);
}

if (!('focusGroup' in HTMLElement.prototype)) {
  $$('[role="toolbar"]').forEach((bar) => {
    const items = [...bar.querySelectorAll('button')];
    items.forEach((b, i) => { b.tabIndex = i ? -1 : 0; });
    bar.addEventListener('focusin', ({ target }) => {
      if (items.includes(target)) items.forEach((b) => { b.tabIndex = b === target ? 0 : -1; });
    });
    bar.addEventListener('keydown', (e) => {
      const idx = items.indexOf(document.activeElement);
      if (idx < 0) return;
      let next = null;
      if (e.key === 'ArrowRight') next = (idx + 1) % items.length;
      else if (e.key === 'ArrowLeft') next = (idx - 1 + items.length) % items.length;
      else if (e.key === 'Home') next = 0;
      else if (e.key === 'End') next = items.length - 1;
      if (next !== null) { e.preventDefault(); items[next].focus(); }
    });
  });
}

// ---------------------------------------------------------------------------
// Background Web Worker Trainer
// ---------------------------------------------------------------------------
function initWorker() {
  if (app.worker) app.worker.terminate();
  app.worker = new Worker(new URL('./core/worker.js', import.meta.url), { type: 'module' });
  app.worker.onmessage = (e) => {
    const msg = e.data;
    if (msg.type === 'initialized') {
      applyCheckpoint(msg.ckpt, { resetHistory: true });
      app.pca = msg.pca;
      app.causalScores = null;
      updateAllViews();
    } else if (msg.type === 'progress') {
      const savedHeadMask = app.model ? app.model.headMask.map((r) => Float32Array.from(r)) : null;
      const savedMlpMask = app.model ? Float32Array.from(app.model.mlpMask) : null;
      applyCheckpoint(msg.ckpt, { resetHistory: false });
      if (savedHeadMask && app.model.headMask.length === savedHeadMask.length) {
        app.model.headMask = savedHeadMask;
        app.model.mlpMask = savedMlpMask;
      }

      app.lossHistory.push({ step: msg.step, loss: msg.loss });
      if (app.lossHistory.length > 260) app.lossHistory.shift();
      app.pca = msg.pca;
      app.causalScores = null;

      $('#kpi-loss').textContent = msg.loss.toFixed(3);
      $('#kpi-ppl').textContent = msg.perplexity.toFixed(2);
      $('#kpi-grad').textContent = msg.gradNorm.toFixed(2);
      $('#kpi-tps').textContent = `${msg.tokensPerSec} tok/s`;

      if (msg.sample) {
        app.evoFeed.unshift({ step: msg.step, loss: msg.loss, sample: msg.sample });
        if (app.evoFeed.length > 10) app.evoFeed.pop();
        renderEvoFeed();
      }
      updateAllViews();
    } else if (msg.type === 'paused') {
      setTrainingUI(false);
    }
  };
}

function applyCheckpoint(ckpt, { resetHistory = false } = {}) {
  const { model, tokenizer, meta } = TransformerLM.importCheckpoint(ckpt, CharTokenizer);
  app.model = model;
  app.tokenizer = tokenizer;

  $('#meta-params').textContent = model.paramCount.toLocaleString('en-US');
  $('#meta-arch').textContent = `${model.config.nLayers}L · ${model.config.nHeads}H · ${model.config.dModel}d`;
  $('#meta-vocab').textContent = tokenizer.vocabSize;
  $('#meta-step').textContent = `step ${model.stepCount}`;

  if (resetHistory) {
    app.lossHistory = meta.lossHistory ? [...meta.lossHistory] : [];
    app.evoFeed = [];
    if (meta.finalLoss !== undefined) {
      $('#kpi-loss').textContent = Number(meta.finalLoss).toFixed(3);
      $('#kpi-ppl').textContent = Math.exp(Math.min(12, meta.finalLoss)).toFixed(2);
    }
    $('#kpi-grad').textContent = '—';
    $('#kpi-tps').textContent = 'ready';
    renderEvoFeed();
  }
}

// ---------------------------------------------------------------------------
// Load Pre-Trained Checkpoint or Initialize From Scratch
// ---------------------------------------------------------------------------
async function loadCorpus(id, { fromScratch = false } = {}) {
  stopStreaming();
  pauseTraining();
  app.corpusId = id;
  app.causalScores = null;
  $$('.seg[data-corpus]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.corpus === id)));

  if (id === 'custom') {
    selectLabTab('custom');
    const txt = $('#custom-corpus').value.trim();
    if (!txt) {
      $('#custom-corpus').value =
        'Artificial intelligence is not an opaque black box.\n' +
        'Every character becomes a vector, and every attention head routes context.\n' +
        'Edit this corpus and train your own live Transformer right inside the browser.\n' +
        'Watch the loss collapse, the embeddings self-organize, and the Logit Lens sharpen.\n';
    }
    if (!fromScratch) return;
  }

  const preset = CORPORA[id];
  if (preset && !fromScratch) {
    app.corpusText = preset.text;
    try {
      const res = await fetch(preset.checkpoint);
      if (!res.ok) throw new Error('HTTP ' + res.status);
      const ckpt = await res.json();
      applyCheckpoint(ckpt, { resetHistory: true });
      $('#prompt-input').value = preset.defaultPrompt;
      app.selectedToken = -1;
      app.pca = app.model.computeEmbeddingPCA(14);
      app.worker.postMessage({ type: 'load', ckpt, text: preset.text, prompt: preset.defaultPrompt });
      updateAllViews();
      announce(`Loaded pre-trained checkpoint: ${preset.name} (loss ${ckpt.meta?.finalLoss ?? '—'})`);
      return;
    } catch {
      // Fallback to training from scratch if checkpoint unavailable
    }
  }

  const rawText = id === 'custom' ? $('#custom-corpus').value.trim() : (preset?.text ?? CORPORA.code.text);
  if (rawText.length < 40) {
    announce('Paste at least 40 characters to train a custom Transformer.');
    return;
  }
  app.corpusText = rawText;
  const prompt = id === 'custom' ? rawText.slice(0, Math.min(26, rawText.length)) : (preset?.defaultPrompt ?? rawText.slice(0, 24));
  $('#prompt-input').value = prompt;
  app.selectedToken = -1;

  app.worker.postMessage({
    type: 'init',
    text: rawText,
    arch: DEFAULT_ARCH,
    prompt,
    weightName: app.weightName,
    seed: Date.now() & 0xffff,
  });

  if (fromScratch) {
    selectLabTab('loss');
    setTimeout(() => startTraining(), 60);
    announce('Weights reset to Gaussian noise — live training started!');
  }
}

function setTrainingUI(running) {
  app.training = running;
  const btn = $('#btn-train-toggle');
  btn.setAttribute('aria-pressed', String(running));
  btn.querySelector('span').textContent = running ? 'Pause' : 'Train Live';
}

function startTraining() {
  if (!app.model) return;
  setTrainingUI(true);
  app.worker.postMessage({ type: 'start', prompt: $('#prompt-input').value.slice(0, 28) });
}

function pauseTraining() {
  if (!app.training) return;
  setTrainingUI(false);
  app.worker?.postMessage({ type: 'pause' });
}

// ---------------------------------------------------------------------------
// Counterfactual 8-Head Causal Ablation Sweep (~12ms in pure JS!)
// ---------------------------------------------------------------------------
function runCausalScan() {
  if (!app.model) return;
  const t0 = performance.now();
  const ctxIds = getContextIds();
  const V = app.model.config.vocabSize;
  const T = ctxIds.length;

  // Baseline un-ablated distribution
  const savedHeads = app.model.headMask.map((r) => Float32Array.from(r));
  const savedMlps = Float32Array.from(app.model.mlpMask);
  app.model.headMask.forEach((r) => r.fill(1));
  app.model.mlpMask.fill(1);

  const baseOut = app.model.forward(ctxIds, null, { trace: false, ignoreMasks: true });
  const baseProbs = softmaxWithTemperature(baseOut.logits.subarray((T - 1) * V, T * V), app.temp, 1.0);

  const scores = new Map();
  let maxKL = 1e-6;
  let topKey = 'L0·H0';
  let topVal = 0;

  for (let l = 0; l < app.model.config.nLayers; l++) {
    for (let h = 0; h < app.model.config.nHeads; h++) {
      app.model.headMask[l][h] = 0;
      const out = app.model.forward(ctxIds, null, { trace: false, ignoreMasks: false });
      const abProbs = softmaxWithTemperature(out.logits.subarray((T - 1) * V, T * V), app.temp, 1.0);
      const kl = klDivergence(baseProbs, abProbs);
      const key = `${l}:${h}`;
      scores.set(key, kl);
      if (kl > maxKL) maxKL = kl;
      if (kl > topVal) { topVal = kl; topKey = `L${l}·H${h}`; }
      app.model.headMask[l][h] = 1;
    }
  }

  // Restore user masks
  app.model.headMask = savedHeads;
  app.model.mlpMask = savedMlps;

  app.causalScores = { map: scores, maxKL };
  updateAllViews();
  const ms = (performance.now() - t0).toFixed(1);
  announce(`Causal scan done in ${ms}ms · Most critical head: ${topKey} (Δ KL ${topVal.toFixed(3)} nats)`);
}

// ---------------------------------------------------------------------------
// Inference, Logit Lens, Brain Surgery & Visual Updates
// ---------------------------------------------------------------------------
function getContextIds() {
  const txt = $('#prompt-input').value;
  let ids = app.tokenizer.encode(txt);
  if (ids.length === 0) ids = new Int32Array([0]);
  const B = app.model.config.blockSize;
  return ids.length > B ? ids.subarray(ids.length - B) : ids;
}

function updateAllViews() {
  if (!app.model || !app.tokenizer) return;
  const ctxIds = getContextIds();
  const inspect = app.model.inspectNext(ctxIds, { temperature: app.temp, topP: app.topP });
  app.lastInspect = inspect;

  $('#stat-entropy').textContent = `${inspect.entropy.toFixed(2)} b`;
  $('#stat-ctx').textContent = `${ctxIds.length}/${app.model.config.blockSize}`;

  const qIdx = app.selectedToken < 0 || app.selectedToken >= inspect.trace.tokens.length
    ? inspect.trace.tokens.length - 1
    : app.selectedToken;

  app.lastLayout = drawAttentionXRay($('#canvas-xray'), inspect.trace, app.tokenizer, {
    layer: app.layer,
    headFilter: app.headFilter,
    selectedToken: qIdx,
    view: app.xrayView,
    headMask: app.model.headMask,
    hoverCell: app.hoverCell,
  });

  renderLogitLens(inspect.trace.logitLens);
  renderProbBars(inspect);
  renderBrainSurgery(inspect.trace);

  // Update active GELU neuron ratios for BOTH layers
  for (let l = 0; l < app.model.config.nLayers; l++) {
    const acts = inspect.trace.mlpEnergy[l];
    let active = 0;
    for (let i = 0; i < acts.length; i++) if (acts[i] > 0.15) active++;
    $(`#mlp-stat-${l}`).textContent = `${Math.round((active / acts.length) * 100)}% active`;
  }
  drawMlpNeurons($('#canvas-mlp'), inspect.trace.mlpEnergy[app.layer]);

  if (app.activeTab === 'loss') {
    drawLossChart($('#canvas-loss'), app.lossHistory, app.tokenizer.vocabSize);
  } else if (app.activeTab === 'pca') {
    if (!app.pca) app.pca = app.model.computeEmbeddingPCA(14);
    const top3 = getTopK(inspect.probs, 3).map((x) => x.id);
    drawEmbeddingPCA($('#canvas-pca'), app.pca, app.tokenizer, top3);
  } else if (app.activeTab === 'weights') {
    drawWeightHeatmap($('#canvas-weights'), app.model.getWeightMatrix(app.weightName));
  }
}

function getTopK(probs, k = 7) {
  return Array.from(probs)
    .map((p, id) => ({ id, p }))
    .sort((a, b) => b.p - a.p)
    .slice(0, k);
}

function renderLogitLens(stages) {
  const host = $('#logit-lens-rows');
  host.innerHTML = '';
  stages.forEach((st, idx) => {
    const isFinal = idx === stages.length - 1;
    const row = document.createElement('div');
    row.className = `lens-row${isFinal ? ' lens-row--final' : ''}`;

    const top3 = getTopK(st.probs, 3);
    const chipsHtml = top3
      .map(
        (t) => `<div class="lens-chip">
          <div class="lens-chip__fill" style="inline-size:${Math.round(t.p * 100)}%"></div>
          <span>${escapeHtml(app.tokenizer.tokenLabel(t.id))}</span>
          <em>${(t.p * 100).toFixed(0)}%</em>
        </div>`
      )
      .join('');

    row.innerHTML = `
      <span class="lens-stage">${isFinal ? 'Output' : st.stage}</span>
      <span class="lens-ent">${st.entropy.toFixed(1)}b</span>
      <div class="lens-chips">${chipsHtml}</div>
    `;
    host.append(row);
  });
}

function renderProbBars(inspect) {
  const host = $('#prob-bars');
  const top = getTopK(inspect.probs, 7);
  const anyAblated =
    app.model.headMask.some((r) => r.some((v) => v === 0)) ||
    app.model.mlpMask.some((v) => v === 0);

  $('#kl-badge').hidden = !anyAblated;
  $('#val-kl').textContent = inspect.klShift.toFixed(3);
  $('#btn-heal').hidden = !anyAblated;

  host.innerHTML = '';
  for (const item of top) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'prob-btn';
    btn.title = `Click to force-inject token "${app.tokenizer.tokenLabel(item.id)}" into the prompt`;
    const pct = (item.p * 100).toFixed(1);
    const basePct = anyAblated ? Math.min(100, inspect.baselineProbs[item.id] * 100) : null;
    const ghost = basePct !== null ? `<span class="prob-bar-ghost" style="inset-inline-start:${basePct.toFixed(1)}%" title="Baseline probability before ablation: ${basePct.toFixed(1)}%"></span>` : '';

    btn.innerHTML = `
      <span class="prob-glyph">${escapeHtml(app.tokenizer.tokenLabel(item.id))}</span>
      <span class="prob-bar-track">
        <span class="prob-bar-fill" style="inline-size:${Math.min(100, item.p * 100).toFixed(1)}%"></span>
        ${ghost}
      </span>
      <span class="prob-pct">${pct}%</span>
      <span class="prob-logit">${inspect.logits[item.id].toFixed(2)}</span>
    `;
    btn.addEventListener('click', () => injectToken(item.id));
    host.append(btn);
  }
}

function renderBrainSurgery(trace) {
  const heads = app.model.analyzeHeads(trace);
  const grid = $('#head-grid');
  grid.innerHTML = '';

  for (const h of heads) {
    const col = HEAD_COLORS[h.head % HEAD_COLORS.length].hex;
    const card = document.createElement('button');
    card.type = 'button';
    card.className = 'head-card';
    card.setAttribute('aria-pressed', String(h.active));
    card.title = `${h.active ? 'Ablate (silence)' : 'Restore'} head L${h.layer}·H${h.head} (${h.role})`;

    const key = `${h.layer}:${h.head}`;
    const kl = app.causalScores?.map.get(key);
    const klBar = kl !== undefined
      ? `<div class="head-kl-track" title="Causal ablation impact: Δ KL = ${kl.toFixed(3)} nats"><div class="head-kl-fill" style="inline-size:${Math.max(4, Math.round((kl / app.causalScores.maxKL) * 100))}%"></div></div>`
      : '';
    const subLabel = kl !== undefined ? `ΔKL ${kl.toFixed(2)}` : `H ${h.entropy.toFixed(2)}b`;

    card.innerHTML = `
      <div class="head-card__top">
        <span>L${h.layer}·H${h.head}</span>
        <span class="head-dot" style="background:${h.active ? col : '#fb7185'}"></span>
      </div>
      <span class="head-card__role">${h.active ? h.role : 'ABLATED'}</span>
      <span class="head-card__ent">${subLabel}</span>
      ${klBar}
    `;
    card.addEventListener('click', () => {
      const next = app.model.headMask[h.layer][h.head] > 0.5 ? 0 : 1;
      app.model.headMask[h.layer][h.head] = next;
      updateAllViews();
      announce(next ? `Restored head L${h.layer}·H${h.head}` : `Ablated head L${h.layer}·H${h.head} — inspect Δ KL shift`);
    });
    grid.append(card);
  }

  $$('.mlp-switch').forEach((btn) => {
    const l = +btn.dataset.mlp;
    btn.setAttribute('aria-pressed', String(app.model.mlpMask[l] > 0.5));
  });
}

function renderEvoFeed() {
  const host = $('#evo-feed');
  host.innerHTML = '';
  if (!app.evoFeed.length) {
    host.innerHTML = '<div class="evo-item"><b>Ready</b><span>Click "From Scratch" or "Train Live" to watch generated text evolve in real time.</span></div>';
    return;
  }
  for (const item of app.evoFeed.slice(0, 6)) {
    const row = document.createElement('div');
    row.className = 'evo-item';
    const preview = item.sample.replace(/\n/g, ' ↵ ');
    row.innerHTML = `<b>#${item.step}</b><span>${escapeHtml(preview)}</span>`;
    host.append(row);
  }
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

// ---------------------------------------------------------------------------
// Token Stepping & Streaming Generation
// ---------------------------------------------------------------------------
function injectToken(tokenId) {
  const ch = app.tokenizer.itos[tokenId] ?? '';
  const box = $('#prompt-input');
  box.value += ch;
  box.scrollTop = box.scrollHeight;
  app.selectedToken = -1;
  app.causalScores = null;
  updateAllViews();
}

function stepOneToken() {
  if (!app.lastInspect) updateAllViews();
  const id = app.model.sampleFromProbs(app.lastInspect.probs);
  injectToken(id);
}

function stopStreaming() {
  app.streaming = false;
  clearInterval(app.streamTimer);
  const b = $('#btn-stream');
  b.setAttribute('aria-pressed', 'false');
  b.textContent = 'Generate';
}

function toggleStreaming() {
  if (app.streaming) { stopStreaming(); return; }
  app.streaming = true;
  const b = $('#btn-stream');
  b.setAttribute('aria-pressed', 'true');
  b.textContent = 'Stop';
  let steps = 0;
  app.streamTimer = setInterval(() => {
    if (!app.streaming || steps++ >= 90) { stopStreaming(); return; }
    stepOneToken();
  }, 65);
}

// ---------------------------------------------------------------------------
// Lab Tabs & Interactive Canvas Picking
// ---------------------------------------------------------------------------
function selectLabTab(tab) {
  app.activeTab = tab;
  $$('[data-tab]').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.tab === tab)));
  $$('[data-pane]').forEach((p) => { p.hidden = p.dataset.pane !== tab; });
  updateAllViews();
}

const xrayCanvas = $('#canvas-xray');
xrayCanvas.addEventListener('click', (e) => {
  if (!app.lastLayout) return;
  const rect = xrayCanvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;

  if (app.xrayView === 'arcs' && app.lastLayout.tokenRects) {
    for (const r of app.lastLayout.tokenRects) {
      if (x >= r.x - 3 && x <= r.x + r.w + 3 && y >= r.y - 6 && y <= r.y + r.h + 18) {
        app.selectedToken = r.i;
        updateAllViews();
        return;
      }
    }
  } else if (app.xrayView === 'matrix' && app.lastLayout.matrixBox) {
    const { ox, oy, cell, T } = app.lastLayout.matrixBox;
    const i = Math.floor((y - oy) / cell);
    if (i >= 0 && i < T) {
      app.selectedToken = i;
      updateAllViews();
    }
  }
});

xrayCanvas.addEventListener('pointermove', (e) => {
  if (app.xrayView !== 'matrix' || !app.lastLayout?.matrixBox) return;
  const rect = xrayCanvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  const { ox, oy, cell, T } = app.lastLayout.matrixBox;
  const i = Math.floor((y - oy) / cell);
  const j = Math.floor((x - ox) / cell);
  const next = i >= 0 && i < T && j >= 0 && j <= i ? { i, j } : null;
  if (next?.i !== app.hoverCell?.i || next?.j !== app.hoverCell?.j) {
    app.hoverCell = next;
    updateAllViews();
  }
});
xrayCanvas.addEventListener('pointerleave', () => {
  if (app.hoverCell) { app.hoverCell = null; updateAllViews(); }
});

// ---------------------------------------------------------------------------
// Wire UI Events
// ---------------------------------------------------------------------------
$$('.seg[data-corpus]').forEach((b) => b.addEventListener('click', () => loadCorpus(b.dataset.corpus)));

$('#btn-train-toggle').addEventListener('click', () => (app.training ? pauseTraining() : startTraining()));
$('#btn-scratch').addEventListener('click', () => loadCorpus(app.corpusId, { fromScratch: true }));
$('#btn-train-custom').addEventListener('click', () => loadCorpus('custom', { fromScratch: true }));

$('#btn-step').addEventListener('click', stepOneToken);
$('#btn-stream').addEventListener('click', toggleStreaming);
$('#btn-reset-prompt').addEventListener('click', () => {
  stopStreaming();
  const p = CORPORA[app.corpusId]?.defaultPrompt ?? app.corpusText.slice(0, 26);
  $('#prompt-input').value = p;
  app.selectedToken = -1;
  app.causalScores = null;
  updateAllViews();
});

$('#prompt-input').addEventListener('input', () => {
  app.selectedToken = -1;
  app.causalScores = null;
  updateAllViews();
});

$('#slider-temp').addEventListener('input', (e) => {
  app.temp = parseFloat(e.target.value);
  $('#val-temp').textContent = app.temp.toFixed(2);
  updateAllViews();
});
$('#slider-topp').addEventListener('input', (e) => {
  app.topP = parseFloat(e.target.value);
  $('#val-topp').textContent = app.topP.toFixed(2);
  updateAllViews();
});

$$('[data-xray-view]').forEach((b) => b.addEventListener('click', () => {
  app.xrayView = b.dataset.xrayView;
  $$('[data-xray-view]').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
  updateAllViews();
}));
$$('[data-layer]').forEach((b) => b.addEventListener('click', () => {
  app.layer = +b.dataset.layer;
  $$('[data-layer]').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
  updateAllViews();
}));
$$('[data-head]').forEach((b) => b.addEventListener('click', () => {
  app.headFilter = +b.dataset.head;
  $$('[data-head]').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
  updateAllViews();
}));

$$('.mlp-switch').forEach((b) => b.addEventListener('click', () => {
  const l = +b.dataset.mlp;
  const next = app.model.mlpMask[l] > 0.5 ? 0 : 1;
  app.model.mlpMask[l] = next;
  updateAllViews();
  announce(next ? `Restored Layer ${l} MLP` : `Bypassed Layer ${l} MLP`);
}));

$('#btn-causal-scan').addEventListener('click', runCausalScan);
$('#btn-heal').addEventListener('click', () => {
  app.model.headMask.forEach((r) => r.fill(1));
  app.model.mlpMask.fill(1);
  updateAllViews();
  announce('All attention heads and MLP blocks restored');
});

$$('[data-tab]').forEach((b) => b.addEventListener('click', () => selectLabTab(b.dataset.tab)));
$('#weight-select').addEventListener('change', (e) => {
  app.weightName = e.target.value;
  app.worker?.postMessage({ type: 'weightName', name: app.weightName });
  updateAllViews();
});

$('#btn-export').addEventListener('click', () => {
  if (!app.model) return;
  const ckpt = app.model.exportCheckpoint(app.tokenizer, {
    corpusId: app.corpusId,
    lossHistory: app.lossHistory.slice(-120),
    finalLoss: app.lossHistory.at(-1)?.loss ?? null,
  });
  const blob = new Blob([JSON.stringify(ckpt)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `glassbox-lm-${app.corpusId}-step${app.model.stepCount}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  announce('Quantized checkpoint (.json) downloaded');
});

$('#file-import').addEventListener('change', async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  try {
    const ckpt = JSON.parse(await file.text());
    if (ckpt.format !== 'glassbox-lm-v1') throw new Error('Unknown checkpoint format');
    pauseTraining();
    applyCheckpoint(ckpt, { resetHistory: true });
    app.pca = app.model.computeEmbeddingPCA(14);
    app.causalScores = null;
    app.worker.postMessage({ type: 'load', ckpt, text: app.corpusText, prompt: $('#prompt-input').value });
    updateAllViews();
    announce(`Imported checkpoint (${app.model.paramCount.toLocaleString('en-US')} params)`);
  } catch {
    announce('Invalid checkpoint file');
  }
  e.target.value = '';
});

$('#btn-guide').addEventListener('click', () => $('#guide-dialog').showModal());

addEventListener('keydown', (e) => {
  if (e.target.closest('input, textarea, select, dialog') || e.metaKey || e.ctrlKey) return;
  if (e.key === ' ') { e.preventDefault(); stepOneToken(); }
  else if (e.key.toLowerCase() === 't') { app.training ? pauseTraining() : startTraining(); }
  else if (e.key === '?') { $('#guide-dialog').showModal(); }
});

let resizeTimer;
addEventListener('resize', () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(updateAllViews, 80);
});

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
initWorker();
loadCorpus('code');
window.GLASSBOX = { app, loadCorpus, stepOneToken, runCausalScan, selectLabTab, updateAllViews };
