// GLASSBOX-LM — Non-blocking Web Worker Trainer.
// Runs AdamW backpropagation in a background thread so the 60 FPS X-Ray UI never stutters.

import { CharTokenizer } from './tokenizer.js';
import { TransformerLM } from './transformer.js';

let model = null;
let tokenizer = null;
let corpusIds = null;
let running = false;
let timer = null;
let config = { batchSize: 3, baseLr: 1.4e-2, minLr: 1.2e-3, totalSteps: 900 };
let promptText = '';
let snapshots = [];

function postTelemetry(res, stepMs) {
  const pca = model.computeEmbeddingPCA(12);
  const weightName = currentWeightName;
  const wm = model.getWeightMatrix(weightName);

  // Sync a compact snapshot of live weights to the main thread for instant inference & X-Ray
  const ckpt = model.exportCheckpoint(tokenizer, { finalLoss: res.loss });

  let sample = null;
  if (model.stepCount === 1 || model.stepCount % 25 === 0) {
    const pIds = tokenizer.encode(promptText);
    const seedIds = pIds.length > 0 ? pIds : new Int32Array([0]);
    const gen = model.generate(seedIds, { maxNewTokens: 70, temperature: 0.72, topP: 0.9 });
    sample = tokenizer.decode(gen);
    snapshots.push({ step: model.stepCount, loss: res.loss, sample });
    if (snapshots.length > 16) snapshots.shift();
  }

  self.postMessage({
    type: 'progress',
    step: model.stepCount,
    loss: res.loss,
    perplexity: res.perplexity,
    gradNorm: res.gradNorm,
    layerGradNorms: res.layerGradNorms,
    tokensPerSec: Math.round((config.batchSize * model.config.blockSize) / Math.max(0.001, stepMs / 1000)),
    pca,
    weightMatrix: { name: wm.name, rows: wm.rows, cols: wm.cols, data: Array.from(wm.data) },
    sample,
    ckpt,
  });
}

let currentWeightName = 'L0.attn.wqkv';

function tick() {
  if (!running || !model || !corpusIds) return;
  const burstSteps = 5;
  const t0 = performance.now();
  let lastRes = null;

  for (let i = 0; i < burstSteps; i++) {
    const s = model.stepCount + 1;
    let lr;
    if (s < 25) lr = config.baseLr * (s / 25);
    else {
      const p = Math.min(1, (s - 25) / Math.max(1, config.totalSteps - 25));
      lr = config.minLr + 0.5 * (config.baseLr - config.minLr) * (1 + Math.cos(Math.PI * p));
    }
    lastRes = model.trainStep(corpusIds, { batchSize: config.batchSize, lr, weightDecay: 0.015 });
  }

  const dt = (performance.now() - t0) / burstSteps;
  if (lastRes) postTelemetry(lastRes, dt);

  if (running) {
    timer = setTimeout(tick, 12);
  }
}

self.onmessage = (e) => {
  const msg = e.data;
  if (msg.type === 'init') {
    running = false;
    clearTimeout(timer);
    snapshots = [];
    tokenizer = CharTokenizer.fromText(msg.text);
    // Repeat very short custom user inputs so random sequence sampling always has plenty of span
    let raw = msg.text;
    while (raw.length < (msg.arch.blockSize + 12) * 3) raw += '\n' + msg.text;
    corpusIds = tokenizer.encode(raw);
    model = new TransformerLM({ ...msg.arch, vocabSize: tokenizer.vocabSize, seed: msg.seed ?? Date.now() & 0xffff });
    promptText = msg.prompt || msg.text.slice(0, 20);
    if (msg.lr) config.baseLr = msg.lr;
    if (msg.batchSize) config.batchSize = msg.batchSize;
    if (msg.weightName) currentWeightName = msg.weightName;

    const initCkpt = model.exportCheckpoint(tokenizer, { finalLoss: Math.log(tokenizer.vocabSize) });
    self.postMessage({
      type: 'initialized',
      paramCount: model.paramCount,
      vocabSize: tokenizer.vocabSize,
      ckpt: initCkpt,
      pca: model.computeEmbeddingPCA(12),
    });
  } else if (msg.type === 'load') {
    running = false;
    clearTimeout(timer);
    const loaded = TransformerLM.importCheckpoint(msg.ckpt, CharTokenizer);
    model = loaded.model;
    tokenizer = loaded.tokenizer;
    let raw = msg.text || '';
    if (raw.length > 0) {
      while (raw.length < (model.config.blockSize + 12) * 3) raw += '\n' + msg.text;
      corpusIds = tokenizer.encode(raw);
    }
    promptText = msg.prompt || '';
    self.postMessage({ type: 'loaded', step: model.stepCount });
  } else if (msg.type === 'start') {
    if (!model || !corpusIds) return;
    running = true;
    if (msg.lr) config.baseLr = msg.lr;
    if (msg.prompt !== undefined) promptText = msg.prompt;
    tick();
  } else if (msg.type === 'pause') {
    running = false;
    clearTimeout(timer);
    self.postMessage({ type: 'paused', step: model?.stepCount ?? 0 });
  } else if (msg.type === 'weightName') {
    currentWeightName = msg.name;
  }
};
