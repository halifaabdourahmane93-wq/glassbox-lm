#!/usr/bin/env node
// Pre-trains the 3 bundled Glassbox-LM checkpoints using our own zero-dependency engine.
// Runs in ~10 seconds on Node.js and writes compact int16-base64 JSON checkpoints.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { CharTokenizer } from '../src/core/tokenizer.js';
import { TransformerLM } from '../src/core/transformer.js';
import { CORPORA, CORPUS_ORDER } from '../src/data/corpora.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

const ARCH = {
  blockSize: 40,
  dModel: 40,
  nHeads: 4,
  nLayers: 2,
  dFF: 112,
};

const STEPS = 1350;
const BATCH_SIZE = 4;
const BASE_LR = 1.5e-2;
const MIN_LR = 1.2e-3;

for (const key of CORPUS_ORDER) {
  const c = CORPORA[key];
  const tok = CharTokenizer.fromText(c.text);
  const ids = tok.encode(c.text);
  const model = new TransformerLM({
    ...ARCH,
    vocabSize: tok.vocabSize,
    seed: key === 'code' ? 42 : key === 'shakespeare' ? 1337 : 2026,
  });

  const t0 = performance.now();
  const lossHistory = [];
  let lastLoss = 0;

  for (let step = 1; step <= STEPS; step++) {
    let lr;
    if (step < 40) lr = BASE_LR * (step / 40);
    else {
      const progress = (step - 40) / (STEPS - 40);
      lr = MIN_LR + 0.5 * (BASE_LR - MIN_LR) * (1 + Math.cos(Math.PI * progress));
    }
    const res = model.trainStep(ids, { batchSize: BATCH_SIZE, lr, weightDecay: 0.01 });
    lastLoss = res.loss;
    if (step === 1 || step % 15 === 0 || step === STEPS) {
      lossHistory.push({ step, loss: Number(res.loss.toFixed(4)) });
    }
  }

  const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
  const sampleIds = model.generate(tok.encode(c.defaultPrompt), { maxNewTokens: 90, temperature: 0.55, topP: 0.9 });
  const sample = tok.decode(sampleIds).replace(/\n/g, ' ↵ ');

  const ckpt = model.exportCheckpoint(tok, {
    corpusId: c.id,
    corpusName: c.name,
    finalLoss: Number(lastLoss.toFixed(4)),
    lossHistory,
    trainedMs: Math.round(performance.now() - t0),
  });

  const outPath = path.join(root, c.checkpoint);
  fs.writeFileSync(outPath, JSON.stringify(ckpt));
  const kb = (fs.statSync(outPath).size / 1024).toFixed(1);
  console.log(`[${key}] params=${model.paramCount} vocab=${tok.vocabSize} loss=${lastLoss.toFixed(3)} time=${elapsed}s size=${kb}KB`);
  console.log(`   sample: ${sample.slice(0, 120)}`);
}
