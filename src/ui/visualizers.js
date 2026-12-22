// GLASSBOX-LM — High-DPI Interactive Mechanistic Interpretability Visualizers.
// 1. Causal Attention X-Ray (Interactive Arcs + Full T×T Matrix Heatmap)
// 2. Live 2D Embedding Space PCA Constellation (Emergent Semantic Clustering)
// 3. Raw Float32 Weight Matrix Crystallization Heatmap
// 4. Loss / Perplexity & Per-Layer Gradient Flow Telemetry Chart
// 5. GELU MLP Neuron Activation Strip

export const HEAD_COLORS = [
  { hex: '#f59e0b', rgb: '245, 158, 11', name: 'Ambre' },
  { hex: '#22d3ee', rgb: '34, 211, 238', name: 'Cyan' },
  { hex: '#10b981', rgb: '16, 185, 129', name: 'Émeraude' },
  { hex: '#fb7185', rgb: '251, 113, 133', name: 'Corail' },
];

const VOWELS = new Set(Array.from('aeiouyAEIOUYàâäéèêëïîôöùûüœæ'));
const DIGITS = new Set(Array.from('0123456789'));
const SYNTAX = new Set(Array.from('{}()[]<>;:,."\'=+-*/!&|^%?_@#\\'));

function tokenCategoryColor(ch) {
  if (ch === ' ' || ch === '\n' || ch === '\t') return '#fb7185';
  if (DIGITS.has(ch)) return '#10b981';
  if (SYNTAX.has(ch)) return '#22d3ee';
  if (VOWELS.has(ch)) return '#f59e0b';
  return '#e2e8f0';
}

function prepCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(10, Math.floor(rect.width));
  const h = Math.max(10, Math.floor(rect.height));
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

// ---------------------------------------------------------------------------
// 1. Causal Attention X-Ray (Arcs mode & Full T×T Matrix mode)
// ---------------------------------------------------------------------------
export function drawAttentionXRay(canvas, trace, tokenizer, opts) {
  const { ctx, w, h } = prepCanvas(canvas);
  ctx.clearRect(0, 0, w, h);

  if (!trace || !trace.tokens.length) return { tokenRects: [] };

  const {
    layer = 0,
    headFilter = -1, // -1 = all active heads, 0..H-1 = single head
    selectedToken = trace.tokens.length - 1,
    view = 'arcs',   // 'arcs' | 'matrix'
    headMask,
    hoverCell = null,
  } = opts;

  const T = trace.tokens.length;
  const qIdx = Math.max(0, Math.min(T - 1, selectedToken));
  const layerAttns = trace.attentions[layer];
  const nHeads = layerAttns.length;

  if (view === 'matrix') {
    // Full lower-triangular Causal Attention Matrix T×T
    const padL = 34;
    const padT = 26;
    const padR = 16;
    const padB = 18;
    const gridW = Math.min(w - padL - padR, h - padT - padB);
    const ox = Math.floor((w - gridW) / 2) + 8;
    const oy = padT;
    const cell = gridW / T;

    // Pick which head(s) to aggregate
    const heads = headFilter >= 0 ? [headFilter] : Array.from({ length: nHeads }, (_, i) => i).filter((hIdx) => !headMask || headMask[layer][hIdx] > 0.5);
    const accent = headFilter >= 0 ? HEAD_COLORS[headFilter % HEAD_COLORS.length] : HEAD_COLORS[0];

    // Subtle background grid
    ctx.fillStyle = 'rgba(255,255,255,0.02)';
    ctx.fillRect(ox, oy, gridW, gridW);

    for (let i = 0; i < T; i++) {
      for (let j = 0; j <= i; j++) {
        let val = 0;
        let topHead = 0;
        let topVal = -1;
        for (const hIdx of heads) {
          const a = layerAttns[hIdx][i * T + j];
          val += a;
          if (a > topVal) { topVal = a; topHead = hIdx; }
        }
        if (heads.length > 1) val /= heads.length;
        const intensity = Math.min(1, Math.pow(val, 0.72) * 1.35);
        const col = headFilter >= 0 ? accent : HEAD_COLORS[topHead % HEAD_COLORS.length];
        ctx.fillStyle = `rgba(${col.rgb}, ${0.05 + intensity * 0.92})`;
        ctx.fillRect(ox + j * cell + 0.5, oy + i * cell + 0.5, Math.max(1, cell - 1), Math.max(1, cell - 1));
      }
    }

    // Highlight selected query row
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.75)';
    ctx.lineWidth = 1.25;
    ctx.strokeRect(ox - 1, oy + qIdx * cell, gridW + 2, cell);

    // Axis token labels
    ctx.font = `${Math.max(8, Math.min(11, Math.floor(cell * 0.72)))}px "JetBrains Mono", monospace`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const step = cell < 11 ? 2 : 1;
    for (let i = 0; i < T; i += step) {
      const lbl = tokenizer.tokenLabel(trace.tokens[i]);
      ctx.fillStyle = i === qIdx ? '#f59e0b' : 'rgba(226,232,240,0.65)';
      ctx.fillText(lbl, ox + (i + 0.5) * cell, oy - 11);
      ctx.fillText(lbl, ox - 14, oy + (i + 0.5) * cell);
    }

    // Hover callout
    if (hoverCell && hoverCell.i >= 0 && hoverCell.i < T && hoverCell.j >= 0 && hoverCell.j <= hoverCell.i) {
      const { i, j } = hoverCell;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(ox + j * cell, oy + i * cell, cell, cell);
      let v = 0;
      for (const hIdx of heads) v += layerAttns[hIdx][i * T + j];
      if (heads.length > 1) v /= heads.length;
      const tip = `Q[${i}:"${tokenizer.tokenLabel(trace.tokens[i])}"] → K[${j}:"${tokenizer.tokenLabel(trace.tokens[j])}"] = ${(v * 100).toFixed(1)}%`;
      ctx.font = '500 11px "JetBrains Mono", monospace';
      const tw = ctx.measureText(tip).width + 16;
      const tx = Math.min(w - tw - 8, Math.max(8, ox + gridW - tw));
      ctx.fillStyle = 'rgba(11, 15, 24, 0.92)';
      ctx.fillRect(tx, oy + 6, tw, 24);
      ctx.strokeStyle = 'rgba(255,255,255,0.16)';
      ctx.strokeRect(tx, oy + 6, tw, 24);
      ctx.fillStyle = '#f8fafc';
      ctx.textAlign = 'left';
      ctx.fillText(tip, tx + 8, oy + 18);
    }

    return {
      matrixBox: { ox, oy, gridW, cell, T },
      tokenRects: [],
    };
  }

  // --- ARCS VIEW: Neural Attention Highway ---
  const padX = 18;
  const usableW = w - padX * 2;
  const slotW = usableW / T;
  const chipW = Math.max(10, Math.min(30, slotW - 3));
  const chipH = 30;
  const baseY = h - 54;
  const topSpace = baseY - 26;

  // Residual stream energy bars underneath each token
  const norms = trace.layerNorms[layer + 1] || trace.layerNorms[0];
  let maxNorm = 1e-4;
  for (let i = 0; i < T; i++) if (norms[i] > maxNorm) maxNorm = norms[i];

  // Draw faint causal arcs for all non-selected heads/tokens in background,
  // and bold luminous arcs from selected query token `qIdx` back to keys `j <= qIdx`!
  const heads = headFilter >= 0 ? [headFilter] : Array.from({ length: nHeads }, (_, i) => i);

  // Subtle ambient background flows across the sequence
  for (const hIdx of heads) {
    if (headMask && headMask[layer][hIdx] < 0.5) continue;
    const mat = layerAttns[hIdx];
    const col = HEAD_COLORS[hIdx % HEAD_COLORS.length];
    for (let i = 1; i < T; i++) {
      if (i === qIdx) continue;
      const x1 = padX + (i + 0.5) * slotW;
      for (let j = 0; j <= i; j++) {
        const a = mat[i * T + j];
        if (a < 0.22) continue;
        const x2 = padX + (j + 0.5) * slotW;
        const span = Math.abs(x1 - x2);
        const arcH = Math.min(topSpace * 0.85, 18 + span * 0.42);
        ctx.beginPath();
        ctx.moveTo(x1, baseY - 2);
        ctx.quadraticCurveTo((x1 + x2) / 2, baseY - arcH, x2, baseY - 2);
        ctx.strokeStyle = `rgba(${col.rgb}, ${a * 0.14})`;
        ctx.lineWidth = 0.8;
        ctx.stroke();
      }
    }
  }

  // Primary luminous arcs for the selected query token qIdx
  const qx = padX + (qIdx + 0.5) * slotW;
  const keyWeights = new Float32Array(T);
  const topArcs = [];

  for (const hIdx of heads) {
    const active = !headMask || headMask[layer][hIdx] > 0.5;
    if (!active) continue;
    const mat = layerAttns[hIdx];
    const col = HEAD_COLORS[hIdx % HEAD_COLORS.length];
    const headOffset = headFilter >= 0 ? 0 : (hIdx - (nHeads - 1) / 2) * 3.2;

    for (let j = 0; j <= qIdx; j++) {
      const a = mat[qIdx * T + j];
      keyWeights[j] = Math.max(keyWeights[j], a);
      if (a < 0.025) continue;

      const kx = padX + (j + 0.5) * slotW;
      const dist = Math.abs(qx - kx);
      const arcH = Math.min(topSpace * 1.65, 58 + Math.pow(dist, 0.88) * 1.15 + hIdx * 16);
      ctx.beginPath();
      if (j === qIdx) {
        ctx.arc(qx + headOffset * 0.5, baseY - 18, 15, 0.25 * Math.PI, 2.25 * Math.PI);
      } else {
        ctx.moveTo(qx + headOffset, baseY - 2);
        ctx.quadraticCurveTo((qx + kx) / 2, baseY - arcH, kx + headOffset * 0.4, baseY - 2);
      }
      ctx.strokeStyle = `rgba(${col.rgb}, ${Math.min(1, 0.14 + a * 1.2)})`;
      ctx.lineWidth = 1.1 + a * 5.6;
      ctx.stroke();

      if (a >= 0.14 && j !== qIdx) {
        const mx = (qx + kx) / 2;
        const my = baseY - arcH * 0.5;
        ctx.fillStyle = `rgba(${col.rgb}, 0.95)`;
        ctx.beginPath();
        ctx.arc(mx, my, 2.4 + a * 2.4, 0, Math.PI * 2);
        ctx.fill();
        topArcs.push({ a, mx, my, col, hIdx });
      }
    }
  }

  // Label top 3 strongest attention weights at their arc peaks without overlap
  topArcs.sort((u, v) => v.a - u.a);
  ctx.font = '600 9.5px "JetBrains Mono", monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  const placed = [];
  for (const arc of topArcs.slice(0, 3)) {
    const label = `H${arc.hIdx} ${(arc.a * 100).toFixed(0)}%`;
    const tw = ctx.measureText(label).width + 8;
    const th = 14;
    let bx = Math.max(tw / 2 + 6, Math.min(w - tw / 2 - 6, arc.mx));
    let by = Math.max(28, arc.my - 10);
    for (let attempt = 0; attempt < 6; attempt++) {
      const hit = placed.some((p) => Math.abs(p.bx - bx) < (p.tw + tw) / 2 + 4 && Math.abs(p.by - by) < th + 3);
      if (!hit) break;
      by -= th + 4;
    }
    placed.push({ bx, by, tw });
    ctx.fillStyle = 'rgba(7, 10, 16, 0.92)';
    ctx.fillRect(bx - tw / 2, by - th / 2, tw, th);
    ctx.strokeStyle = `rgba(${arc.col.rgb}, 0.65)`;
    ctx.lineWidth = 0.85;
    ctx.strokeRect(bx - tw / 2, by - th / 2, tw, th);
    ctx.fillStyle = arc.col.hex;
    ctx.fillText(label, bx, by + 0.5);
  }

  // Draw clickable token chips & residual energy bars
  const tokenRects = [];
  const fontSize = Math.max(9, Math.min(13, Math.floor(chipW * 0.62)));
  ctx.font = `600 ${fontSize}px "JetBrains Mono", monospace`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';

  for (let i = 0; i < T; i++) {
    const cx = padX + (i + 0.5) * slotW;
    const x = cx - chipW / 2;
    const y = baseY;
    const isQ = i === qIdx;
    const isFuture = i > qIdx;
    const kw = keyWeights[i];

    tokenRects.push({ i, x, y, w: chipW, h: chipH });

    // Residual energy bar underneath
    const barH = Math.max(2, (norms[i] / maxNorm) * 14);
    ctx.fillStyle = isQ ? '#f59e0b' : isFuture ? 'rgba(148,163,184,0.12)' : `rgba(34, 211, 238, ${0.18 + kw * 0.7})`;
    ctx.fillRect(cx - Math.max(1.5, chipW * 0.18), y + chipH + 5, Math.max(3, chipW * 0.36), barH);

    // Chip background
    ctx.fillStyle = isQ
      ? 'rgba(245, 158, 11, 0.24)'
      : isFuture
        ? 'rgba(255, 255, 255, 0.02)'
        : `rgba(255, 255, 255, ${0.04 + kw * 0.22})`;
    ctx.strokeStyle = isQ
      ? '#f59e0b'
      : kw > 0.14
        ? `rgba(245, 158, 11, ${0.35 + kw * 0.65})`
        : 'rgba(255, 255, 255, 0.08)';
    ctx.lineWidth = isQ ? 1.5 : 1;

    ctx.beginPath();
    ctx.roundRect(x, y, chipW, chipH, 6);
    ctx.fill();
    ctx.stroke();

    // Token glyph
    ctx.fillStyle = isQ ? '#fef3c7' : isFuture ? 'rgba(148,163,184,0.32)' : '#f1f5f9';
    ctx.fillText(tokenizer.tokenLabel(trace.tokens[i]), cx, y + chipH / 2 + 0.5);
  }

  // Top legend inside canvas
  ctx.font = '500 10.5px "JetBrains Mono", monospace';
  ctx.textAlign = 'left';
  ctx.fillStyle = 'rgba(226, 232, 240, 0.58)';
  const qLbl = tokenizer.tokenLabel(trace.tokens[qIdx]);
  ctx.fillText(`QUERY #${qIdx} "${qLbl}" · LAYER L${layer} · ${headFilter >= 0 ? `HEAD H${headFilter}` : 'ALL ACTIVE HEADS'}`, 14, 15);

  return { tokenRects };
}

// ---------------------------------------------------------------------------
// 2. Live 2D Embedding Space PCA Constellation
// ---------------------------------------------------------------------------
export function drawEmbeddingPCA(canvas, pca, tokenizer, highlightIds = []) {
  const { ctx, w, h } = prepCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  if (!pca || !pca.points.length) return;

  const pad = 26;
  const cx = w / 2;
  const cy = h / 2 + 4;
  const rx = (w - pad * 2) / 2;
  const ry = (h - pad * 2 - 14) / 2;

  // Crosshair axes
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.06)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad, cy); ctx.lineTo(w - pad, cy);
  ctx.moveTo(cx, pad + 6); ctx.lineTo(cx, h - pad);
  ctx.stroke();

  const hiSet = new Set(highlightIds);

  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';

  for (const pt of pca.points) {
    const ch = tokenizer.itos[pt.id];
    const lbl = tokenizer.tokenLabel(pt.id);
    const x = cx + pt.x * rx * 0.92;
    const y = cy - pt.y * ry * 0.92;
    const col = tokenCategoryColor(ch);
    const isHi = hiSet.has(pt.id);

    if (isHi) {
      ctx.beginPath();
      ctx.arc(x, y, 12, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(245, 158, 11, 0.16)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(245, 158, 11, 0.85)';
      ctx.lineWidth = 1.25;
      ctx.stroke();
    }

    ctx.beginPath();
    ctx.arc(x, y, isHi ? 3.2 : 2.1, 0, Math.PI * 2);
    ctx.fillStyle = col;
    ctx.fill();

    ctx.font = `${isHi ? '700 11px' : '500 9.5px'} "JetBrains Mono", monospace`;
    ctx.fillStyle = isHi ? '#ffffff' : col;
    ctx.fillText(lbl, x, y - 9);
  }

  // Variance badge
  ctx.font = '500 10px "JetBrains Mono", monospace';
  ctx.textAlign = 'left';
  ctx.fillStyle = 'rgba(226,232,240,0.55)';
  ctx.fillText(`PC1 + PC2 · ${(pca.explainedRatio * 100).toFixed(1)}% variance`, 10, 13);
}

// ---------------------------------------------------------------------------
// 3. Raw Float32 Weight Matrix Crystallization Heatmap
// ---------------------------------------------------------------------------
const offscreen = document.createElement('canvas');
export function drawWeightHeatmap(canvas, matrix) {
  const { ctx, w, h } = prepCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  if (!matrix || !matrix.data || !matrix.rows || !matrix.cols) return;

  const { rows, cols, data } = matrix;
  let maxAbs = 1e-5;
  let sumSq = 0;
  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    const a = Math.abs(v);
    if (a > maxAbs) maxAbs = a;
    sumSq += v * v;
  }
  const std = Math.sqrt(sumSq / data.length);

  offscreen.width = cols;
  offscreen.height = rows;
  const octx = offscreen.getContext('2d');
  const img = octx.createImageData(cols, rows);
  const px = img.data;

  for (let i = 0; i < rows * cols; i++) {
    const v = data[i] / maxAbs; // -1 .. +1
    const mag = Math.min(1, Math.pow(Math.abs(v), 0.72));
    const idx = i * 4;
    if (v >= 0) {
      // obsidian -> blazing amber-gold
      px[idx] = Math.round(11 + mag * 240);
      px[idx + 1] = Math.round(14 + mag * 156);
      px[idx + 2] = Math.round(22 + mag * 14);
    } else {
      // obsidian -> electric cyan
      px[idx] = Math.round(11 + mag * 24);
      px[idx + 1] = Math.round(14 + mag * 195);
      px[idx + 2] = Math.round(22 + mag * 224);
    }
    px[idx + 3] = 255;
  }
  octx.putImageData(img, 0, 0);

  const padT = 22;
  const padB = 8;
  const padX = 10;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(offscreen, padX, padT, w - padX * 2, h - padT - padB);

  ctx.strokeStyle = 'rgba(255,255,255,0.1)';
  ctx.lineWidth = 1;
  ctx.strokeRect(padX, padT, w - padX * 2, h - padT - padB);

  ctx.font = '500 10px "JetBrains Mono", monospace';
  ctx.fillStyle = 'rgba(226,232,240,0.65)';
  ctx.textAlign = 'left';
  ctx.fillText(`${matrix.name} [${rows}×${cols}]`, padX, 13);
  ctx.textAlign = 'right';
  ctx.fillText(`σ=${std.toFixed(3)} · max=${maxAbs.toFixed(2)}`, w - padX, 13);
}

// ---------------------------------------------------------------------------
// 4. Loss Curve + Random-Chance Ceiling
// ---------------------------------------------------------------------------
export function drawLossChart(canvas, history, vocabSize = 64) {
  const { ctx, w, h } = prepCanvas(canvas);
  ctx.clearRect(0, 0, w, h);

  const padL = 34, padR = 14, padT = 18, padB = 22;
  const gw = w - padL - padR;
  const gh = h - padT - padB;
  const maxLoss = Math.max(Math.log(Math.max(2, vocabSize)) * 1.05, ...history.map((d) => d.loss), 1.5);

  // Horizontal grid lines
  ctx.font = '400 9.5px "JetBrains Mono", monospace';
  ctx.fillStyle = 'rgba(148,163,184,0.55)';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= 3; i++) {
    const val = (maxLoss * (3 - i)) / 3;
    const y = padT + (gh * i) / 3;
    ctx.strokeStyle = 'rgba(255,255,255,0.055)';
    ctx.beginPath();
    ctx.moveTo(padL, y); ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillText(val.toFixed(1), padL - 6, y);
  }

  // Random uniform baseline ln(V)
  const randLoss = Math.log(Math.max(2, vocabSize));
  const randY = padT + (1 - randLoss / maxLoss) * gh;
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = 'rgba(251, 113, 133, 0.35)';
  ctx.beginPath();
  ctx.moveTo(padL, randY); ctx.lineTo(w - padR, randY);
  ctx.stroke();
  ctx.restore();
  ctx.textAlign = 'left';
  ctx.fillStyle = 'rgba(251, 113, 133, 0.7)';
  ctx.fillText(`random baseline ln(V)=${randLoss.toFixed(2)}`, padL + 4, randY - 8);

  if (!history.length) return;

  const minS = history[0].step;
  const maxS = Math.max(minS + 1, history[history.length - 1].step);

  // Gradient fill under loss curve
  const grad = ctx.createLinearGradient(0, padT, 0, padT + gh);
  grad.addColorStop(0, 'rgba(245, 158, 11, 0.28)');
  grad.addColorStop(1, 'rgba(245, 158, 11, 0.0)');

  ctx.beginPath();
  history.forEach((pt, idx) => {
    const x = padL + ((pt.step - minS) / (maxS - minS)) * gw;
    const y = padT + (1 - Math.min(maxLoss, pt.loss) / maxLoss) * gh;
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });

  // Stroke
  ctx.strokeStyle = '#f59e0b';
  ctx.lineWidth = 2;
  ctx.stroke();

  // Fill
  const lastX = padL + ((history[history.length - 1].step - minS) / (maxS - minS)) * gw;
  const lastY = padT + (1 - Math.min(maxLoss, history[history.length - 1].loss) / maxLoss) * gh;
  ctx.lineTo(lastX, padT + gh);
  ctx.lineTo(padL, padT + gh);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  // Live dot
  ctx.beginPath();
  ctx.arc(lastX, lastY, 3.5, 0, Math.PI * 2);
  ctx.fillStyle = '#fef3c7';
  ctx.fill();

  ctx.textAlign = 'right';
  ctx.fillStyle = 'rgba(226,232,240,0.6)';
  ctx.fillText(`step ${history[history.length - 1].step}`, w - padR, h - 8);
}

// ---------------------------------------------------------------------------
// 5. GELU MLP Neuron Firing Strip
// ---------------------------------------------------------------------------
export function drawMlpNeurons(canvas, activations) {
  const { ctx, w, h } = prepCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  if (!activations || !activations.length) return { activeRatio: 0 };

  const n = activations.length;
  let maxA = 0.2;
  let active = 0;
  for (let i = 0; i < n; i++) {
    const a = Math.abs(activations[i]);
    if (a > maxA) maxA = a;
    if (activations[i] > 0.15) active++;
  }

  const bw = w / n;
  const midY = h * 0.72;
  for (let i = 0; i < n; i++) {
    const v = activations[i] / maxA;
    const barH = Math.abs(v) * (v >= 0 ? midY - 4 : h - midY - 4);
    ctx.fillStyle = v >= 0
      ? `rgba(245, 158, 11, ${0.22 + Math.min(1, v) * 0.78})`
      : `rgba(34, 211, 238, ${0.25 + Math.min(1, -v) * 0.7})`;
    const y = v >= 0 ? midY - barH : midY;
    ctx.fillRect(i * bw, y, Math.max(1, bw - 0.6), Math.max(1.5, barH));
  }
  ctx.fillStyle = 'rgba(255,255,255,0.12)';
  ctx.fillRect(0, midY, w, 1);

  return { activeRatio: active / n };
}
