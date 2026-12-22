import test from 'node:test';
import assert from 'node:assert/strict';
import { CharTokenizer } from '../src/core/tokenizer.js';
import {
  TransformerLM,
  softmaxWithTemperature,
  klDivergence,
  shannonEntropy,
} from '../src/core/transformer.js';

test('Finite-difference numerical gradient check across ALL Transformer parameter tensors', () => {
  // Small model for exhaustive numerical verification of every single parameter family
  const model = new TransformerLM({
    vocabSize: 11,
    blockSize: 8,
    dModel: 8,
    nHeads: 2,
    nLayers: 2,
    dFF: 16,
    seed: 7,
  });

  const x = new Int32Array([1, 4, 2, 7, 3, 5]);
  const y = new Int32Array([4, 2, 7, 3, 5, 9]);

  model.zeroGrad();
  const { cache } = model.forward(x, y);
  model.backward(cache, 1.0);

  // Float32 central differences: eps = 1e-3 balances truncation & float32 roundoff
  const eps = 1e-3;
  let checked = 0;

  for (const p of model.params) {
    // Check up to 4 representative entries per tensor (start, middle, end)
    const indices = new Set([
      0,
      Math.floor(p.size / 3),
      Math.floor((2 * p.size) / 3),
      p.size - 1,
    ]);
    for (const idx of indices) {
      const analytic = p.grad[idx];
      const orig = p.data[idx];

      p.data[idx] = orig + eps;
      const lossPlus = model.forward(x, y).loss;
      p.data[idx] = orig - eps;
      const lossMinus = model.forward(x, y).loss;
      p.data[idx] = orig;

      const numeric = (lossPlus - lossMinus) / (2 * eps);
      const absErr = Math.abs(analytic - numeric);
      const relErr = absErr / Math.max(1e-4, Math.abs(analytic) + Math.abs(numeric));

      assert.ok(
        absErr < 2e-3 || relErr < 2e-2,
        `Gradient mismatch in ${p.name}[${idx}]: analytic=${analytic}, numeric=${numeric}, absErr=${absErr}, relErr=${relErr}`
      );
      checked++;
    }
  }

  assert.ok(checked >= 90, `Expected exhaustive tensor coverage, checked ${checked} gradients`);
});

test('Causal self-attention strictly prevents future token leakage', () => {
  const model = new TransformerLM({
    vocabSize: 16,
    blockSize: 10,
    dModel: 16,
    nHeads: 4,
    nLayers: 2,
    dFF: 32,
    seed: 101,
  });

  const seqA = new Int32Array([1, 2, 3, 4, 5, 6]);
  const seqB = new Int32Array([1, 2, 3, 9, 12, 15]); // identical prefix [0..2], altered future [3..5]

  const outA = model.forward(seqA);
  const outB = model.forward(seqB);
  const V = model.config.vocabSize;

  // Positions 0, 1, 2 MUST have bit-identical logits
  for (let t = 0; t < 3; t++) {
    for (let v = 0; v < V; v++) {
      assert.equal(
        outA.logits[t * V + v],
        outB.logits[t * V + v],
        `Causal leak detected at position ${t}, vocab ${v}`
      );
    }
  }

  // Position 3 MUST differ since token 3 changed
  let diff3 = 0;
  for (let v = 0; v < V; v++) diff3 += Math.abs(outA.logits[3 * V + v] - outB.logits[3 * V + v]);
  assert.ok(diff3 > 1e-4, 'Logits at perturbed position should differ');
});

test('Live training converges sharply on structured text and reduces cross-entropy loss', () => {
  const text = 'function compute(x) { return x * x + 1; }\n'.repeat(12);
  const tok = CharTokenizer.fromText(text);
  const ids = tok.encode(text);
  const model = new TransformerLM({
    vocabSize: tok.vocabSize,
    blockSize: 24,
    dModel: 24,
    nHeads: 4,
    nLayers: 2,
    dFF: 64,
    seed: 2026,
  });

  const initialLoss = model.forward(ids.subarray(0, 24), ids.subarray(1, 25)).loss;
  let lastLoss = initialLoss;
  for (let step = 0; step < 90; step++) {
    lastLoss = model.trainStep(ids, { batchSize: 2, lr: 8e-3 }).loss;
  }

  assert.ok(
    lastLoss < initialLoss * 0.35,
    `Loss should drop dramatically during training (initial=${initialLoss.toFixed(3)}, final=${lastLoss.toFixed(3)})`
  );
});

test('Logit Lens, Head Ablation KL-Divergence & Head Circuit Classifier work consistently', () => {
  const text = 'const alpha = compute(beta); const gamma = compute(delta);\n'.repeat(6);
  const tok = CharTokenizer.fromText(text);
  const ids = tok.encode(text);
  const model = new TransformerLM({
    vocabSize: tok.vocabSize,
    blockSize: 32,
    dModel: 24,
    nHeads: 4,
    nLayers: 2,
    dFF: 64,
    seed: 9,
  });
  for (let i = 0; i < 30; i++) model.trainStep(ids, { batchSize: 2, lr: 8e-3 });

  const prompt = tok.encode('const alpha = comp');
  const clean = model.inspectNext(prompt);
  assert.equal(clean.klShift, 0, 'Un-ablated model must have zero KL shift');
  // Embedding + 2 layers * (Attn + MLP) = 5 Logit Lens stages
  assert.equal(clean.trace.logitLens.length, 5);
  for (const stage of clean.trace.logitLens) {
    const sum = stage.probs.reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sum - 1) < 1e-4, `Logit Lens stage ${stage.stage} probs must sum to 1`);
  }

  const heads = model.analyzeHeads(clean.trace);
  assert.equal(heads.length, 8);
  assert.ok(heads.every((h) => h.entropy >= 0 && typeof h.role === 'string'));

  // Silence Head 0 in Layer 0 -> must produce measurable non-zero KL shift
  model.headMask[0][0] = 0;
  const ablated = model.inspectNext(prompt);
  assert.ok(ablated.klShift > 0, `Ablating an active trained head should shift distribution (KL=${ablated.klShift})`);
});

test('Quantized int16-base64 checkpoint export/import preserves logits with high fidelity', () => {
  const tok = CharTokenizer.fromText('abcdef012345{}() ');
  const model = new TransformerLM({
    vocabSize: tok.vocabSize,
    blockSize: 16,
    dModel: 16,
    nHeads: 4,
    nLayers: 2,
    dFF: 32,
    seed: 55,
  });
  const ids = tok.encode('abc(012){def}');
  const before = model.forward(ids).logits;

  const ckpt = model.exportCheckpoint(tok, { corpus: 'unit-test' });
  const json = JSON.stringify(ckpt);
  const { model: restored, tokenizer: restoredTok } = TransformerLM.importCheckpoint(
    JSON.parse(json),
    CharTokenizer
  );

  assert.equal(restoredTok.vocabSize, tok.vocabSize);
  const after = restored.forward(ids).logits;
  let maxDiff = 0;
  for (let i = 0; i < before.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(before[i] - after[i]));
  }
  assert.ok(maxDiff < 5e-3, `Quantized roundtrip max logit error too large: ${maxDiff}`);
});

test('Embedding 2D PCA returns normalized finite coordinates and valid explained variance', () => {
  const model = new TransformerLM({ vocabSize: 20, blockSize: 16, dModel: 16, nHeads: 4, nLayers: 1, dFF: 32 });
  const pca = model.computeEmbeddingPCA();
  assert.equal(pca.points.length, 20);
  assert.ok(pca.explainedRatio > 0 && pca.explainedRatio <= 1.0001);
  for (const pt of pca.points) {
    assert.ok(Number.isFinite(pt.x) && Number.isFinite(pt.y));
    assert.ok(Math.abs(pt.x) <= 1.0001 && Math.abs(pt.y) <= 1.0001);
  }
});

test('Softmax temperature, Top-P nucleus filtering, Shannon entropy & KL divergence', () => {
  const logits = new Float32Array([4.0, 2.0, 0.5, -1.0, -3.0]);
  const sharp = softmaxWithTemperature(logits, 0.3, 1.0);
  const flat = softmaxWithTemperature(logits, 2.0, 1.0);
  assert.ok(shannonEntropy(sharp) < shannonEntropy(flat), 'Lower temperature must reduce entropy');

  const nuc = softmaxWithTemperature(logits, 1.0, 0.8);
  assert.ok(nuc[4] === 0, 'Top-P nucleus must zero out tail tokens');
  assert.ok(Math.abs(nuc.reduce((a, b) => a + b, 0) - 1) < 1e-5);
  assert.ok(klDivergence(sharp, flat) > 0);
});
