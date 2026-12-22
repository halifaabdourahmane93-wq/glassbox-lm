#!/usr/bin/env node
// GLASSBOX-LM CLI — Zero-dependency Transformer trainer, generator & mechanistic X-Ray
// right in your terminal.
//
// Usage:
//   node cli.mjs train --corpus code --steps 400 --out model.json
//   node cli.mjs train --file mydata.txt --steps 500 --out custom.json
//   node cli.mjs generate --model assets/ckpt-code.json --prompt "export function " --tokens 140
//   node cli.mjs inspect --model assets/ckpt-code.json --prompt "export function clamp(val"

import fs from 'node:fs';
import { CharTokenizer } from './src/core/tokenizer.js';
import { TransformerLM } from './src/core/transformer.js';
import { CORPORA } from './src/data/corpora.js';

const C = {
  reset: '\x1b[0m',
  bold: '\x1b[1m',
  dim: '\x1b[2m',
  amber: '\x1b[33m',
  cyan: '\x1b[36m',
  green: '\x1b[32m',
  rose: '\x1b[31m',
};

function parseArgs(argv) {
  const cmd = argv[2] || 'help';
  const flags = {};
  for (let i = 3; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--')) {
      const k = a.slice(2);
      const next = argv[i + 1];
      if (next && !next.startsWith('--')) { flags[k] = next; i++; }
      else flags[k] = true;
    }
  }
  return { cmd, flags };
}

function bar(p, width = 22) {
  const filled = Math.round(p * width);
  return '█'.repeat(filled) + '░'.repeat(Math.max(0, width - filled));
}

const { cmd, flags } = parseArgs(process.argv);

if (cmd === 'train') {
  const corpusKey = flags.corpus || 'code';
  const text = flags.file
    ? fs.readFileSync(flags.file, 'utf8')
    : (CORPORA[corpusKey]?.text ?? CORPORA.code.text);
  const steps = parseInt(flags.steps || '400', 10);
  const dModel = parseInt(flags.dmodel || '40', 10);
  const nLayers = parseInt(flags.layers || '2', 10);
  const out = flags.out || 'checkpoint.json';

  const tok = CharTokenizer.fromText(text);
  let padded = text;
  while (padded.length < 200) padded += '\n' + text;
  const ids = tok.encode(padded);
  const model = new TransformerLM({
    vocabSize: tok.vocabSize,
    blockSize: 40,
    dModel,
    nHeads: 4,
    nLayers,
    dFF: Math.round(dModel * 2.8),
    seed: parseInt(flags.seed || '42', 10),
  });

  console.log(`${C.bold}${C.amber}GLASSBOX-LM${C.reset} · training ${model.paramCount.toLocaleString()} params (${nLayers}L · ${dModel}d · vocab=${tok.vocabSize})`);
  const t0 = performance.now();
  let lastLoss = 0;
  for (let s = 1; s <= steps; s++) {
    const lr = s < 25 ? 7.5e-3 * (s / 25) : 8e-4 + 0.5 * (7.5e-3 - 8e-4) * (1 + Math.cos(Math.PI * ((s - 25) / Math.max(1, steps - 25))));
    const res = model.trainStep(ids, { batchSize: 4, lr });
    lastLoss = res.loss;
    if (s === 1 || s % Math.max(1, Math.floor(steps / 10)) === 0 || s === steps) {
      console.log(`  step ${String(s).padStart(4)}/${steps}  loss=${C.cyan}${res.loss.toFixed(4)}${C.reset}  ppl=${res.perplexity.toFixed(2).padStart(6)}  |g|=${res.gradNorm.toFixed(3)}`);
    }
  }
  const ckpt = model.exportCheckpoint(tok, { finalLoss: Number(lastLoss.toFixed(4)) });
  fs.writeFileSync(out, JSON.stringify(ckpt));
  console.log(`${C.green}✓ Saved quantized checkpoint to ${out}${C.reset} (${((performance.now() - t0) / 1000).toFixed(2)}s)`);
} else if (cmd === 'generate') {
  const modelPath = flags.model || 'assets/ckpt-code.json';
  const raw = JSON.parse(fs.readFileSync(modelPath, 'utf8'));
  const { model, tokenizer } = TransformerLM.importCheckpoint(raw, CharTokenizer);
  const prompt = flags.prompt || 'export function ';
  const maxNewTokens = parseInt(flags.tokens || '140', 10);
  const temperature = parseFloat(flags.temp || '0.7');
  const topP = parseFloat(flags.topp || '0.92');

  const ids = model.generate(tokenizer.encode(prompt), { maxNewTokens, temperature, topP });
  console.log(`${C.bold}${C.amber}Prompt:${C.reset} ${prompt}`);
  console.log(`${C.cyan}${tokenizer.decode(ids)}${C.reset}`);
} else if (cmd === 'inspect') {
  const modelPath = flags.model || 'assets/ckpt-code.json';
  const raw = JSON.parse(fs.readFileSync(modelPath, 'utf8'));
  const { model, tokenizer } = TransformerLM.importCheckpoint(raw, CharTokenizer);
  const prompt = flags.prompt || 'export function clamp(val';
  const temp = parseFloat(flags.temp || '0.8');

  if (flags.ablate) {
    const [l, h] = flags.ablate.split(':').map(Number);
    if (model.headMask[l]?.[h] !== undefined) {
      model.headMask[l][h] = 0;
      console.log(`${C.rose}⚡ Ablated Head L${l}·H${h}${C.reset}`);
    }
  }

  const res = model.inspectNext(tokenizer.encode(prompt), { temperature: temp, topP: 1.0 });
  const heads = model.analyzeHeads(res.trace);

  console.log(`\n${C.bold}${C.amber}GLASSBOX-LM MECHANISTIC X-RAY${C.reset}`);
  console.log(`${C.dim}Context:${C.reset} "${prompt}"  ${C.dim}Entropy:${C.reset} ${res.entropy.toFixed(2)} bits  ${C.dim}Ablation KL:${C.reset} ${res.klShift.toFixed(4)} nats\n`);

  console.log(`${C.bold}1. LOGIT LENS (Layer-by-Layer Prediction Decoding)${C.reset}`);
  for (const stage of res.trace.logitLens) {
    const top = Array.from(stage.probs)
      .map((p, i) => ({ i, p }))
      .sort((a, b) => b.p - a.p)
      .slice(0, 3);
    const fmt = top.map((x) => `${C.cyan}'${tokenizer.tokenLabel(x.i)}'${C.reset} ${(x.p * 100).toFixed(1)}%`).join('  │  ');
    console.log(`  ${stage.stage.padEnd(11)}  H=${stage.entropy.toFixed(2)}b   ${fmt}`);
  }

  console.log(`\n${C.bold}2. TOP NEXT-TOKEN PROBABILITIES (T=${temp})${C.reset}`);
  const topK = Array.from(res.probs)
    .map((p, i) => ({ i, p, logit: res.logits[i] }))
    .sort((a, b) => b.p - a.p)
    .slice(0, 6);
  for (const item of topK) {
    const lbl = `'${tokenizer.tokenLabel(item.i)}'`.padEnd(5);
    console.log(`  ${C.amber}${lbl}${C.reset} ${C.green}${bar(item.p)}${C.reset} ${(item.p * 100).toFixed(1).padStart(5)}%  ${C.dim}(logit ${item.logit.toFixed(2)})${C.reset}`);
  }

  console.log(`\n${C.bold}3. EMERGENT ATTENTION HEAD CIRCUITS${C.reset}`);
  for (const h of heads) {
    const state = h.active ? `${C.green}ON ${C.reset}` : `${C.rose}OFF${C.reset}`;
    console.log(`  L${h.layer}·H${h.head} [${state}]  ${h.role.padEnd(13)}  entropy=${h.entropy.toFixed(2)} bits  prev=${(h.scores.prevScore * 100).toFixed(0)}%  anchor=${(h.scores.bosScore * 100).toFixed(0)}%`);
  }
  console.log('');
} else {
  console.log(`${C.bold}${C.amber}GLASSBOX-LM CLI${C.reset} — Zero-dependency Transformer & Mechanistic Interpretability Engine

Commands:
  ${C.cyan}node cli.mjs train${C.reset}     --corpus code|shakespeare|manifesto [--file path] [--steps 400] [--out model.json]
  ${C.cyan}node cli.mjs generate${C.reset}  --model assets/ckpt-code.json --prompt "export function " [--tokens 140] [--temp 0.7]
  ${C.cyan}node cli.mjs inspect${C.reset}   --model assets/ckpt-code.json --prompt "export function clamp(val" [--ablate 0:1]
`);
}
