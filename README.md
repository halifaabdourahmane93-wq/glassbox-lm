# GLASSBOX·LM

> **A complete GPT-2 Pre-LN Transformer built from scratch in pure JavaScript (`Float32Array`) with zero dependencies — paired with a real-time Mechanistic Interpretability Studio and ANSI-colored Node.js CLI.**

[![Verify Autograd & Deploy GitHub Pages](https://github.com/halifaabdourahmane93-wq/glassbox-lm/actions/workflows/deploy.yml/badge.svg)](https://github.com/halifaabdourahmane93-wq/glassbox-lm/actions/workflows/deploy.yml)
![Zero Dependencies](https://img.shields.io/badge/dependencies-0-10b981)
![Pure ES Modules](https://img.shields.io/badge/runtime-Browser%20%2B%20Node%2022-22d3ee)
![License: MIT](https://img.shields.io/badge/license-MIT-f59e0b)

### Live Interactive Studio
**[Launch GLASSBOX·LM Live on GitHub Pages →](https://halifaabdourahmane93-wq.github.io/glassbox-lm/)**

![GLASSBOX-LM Live Studio](assets/preview-studio.png)

---

## Why GLASSBOX·LM?

Most browser AI demos either wrap an external runtime (ONNX/WebLLM/TensorFlow.js) or render static visualizations of frozen weights. **GLASSBOX·LM** implements **the entire deep learning stack from scratch** — forward pass, exact reverse-mode backpropagation, Causal Multi-Head Self-Attention, AdamW with global gradient clipping, quantized int16 checkpoints, and live mechanistic interpretability probes — in **~850 lines of dependency-free JavaScript**.

### What You Can Do Live

1. **Train a Real Transformer from Random Noise in Your Browser**
   - Click **From Scratch** or paste **any custom text** (source code, prose, logs, lyrics) under **Custom Text**.
   - A dedicated background **Web Worker** (`src/core/worker.js`) runs live AdamW backpropagation without dropping UI frames, streaming loss, perplexity, gradient norms, throughput (`tok/s`), and live text evolution snapshots.
2. **Causal Attention X-Ray (Interactive Flow + $T \times T$ Matrix)**
   - Inspect exact attention weights $A^{(l,h)}_{i,j}$ across layers (`L0`, `L1`) and heads (`H0`–`H3`).
   - Click any token in the context stream to trace its causal attention arcs, or switch to **Matrix $T \times T$** and hover cells for exact numeric attention weights.
3. **Live Logit Lens (Layer-by-Layer Thought Decoder)**
   - Applies the final `LayerNorm + lmHead` unembedding matrix directly to every intermediate residual stream state:
     `Embedding → L0·Attn → L0·MLP → L1·Attn → L1·MLP (Output)`.
   - Watch the model refine its top-3 token hypotheses and collapse Shannon entropy (bits) layer by layer before emitting a single character.
4. **Live Brain Surgery & Counterfactual Causal Scan ($D_{\text{KL}}$)**
   - Silence any individual attention head (`L0·H0`..`L1·H3`) or bypass any MLP block (`L0·MLP`, `L1·MLP`) with one click.
   - Immediately observe the exact Kullback–Leibler divergence $D_{\text{KL}}(P_{\text{base}} \parallel P_{\text{ablated}})$ and baseline ghost markers on the next-token probability bars.
   - Click **Causal Scan** to run an instant counterfactual ablation sweep across all 8 attention heads and rank their exact causal necessity on the current token.
   - Automated circuit classification labels each head's emergent role (`Prev-Token`, `Self-Focus`, `Anchor / BOS`, `Local N-Gram`, `Broad Context`).
5. **Multiverse Token Steering & Live Softmax Shaping**
   - Drag **Temperature** and **Top-P (Nucleus)** sliders to reshape the live probability distribution in real time.
   - Click **any candidate token** in the probability bar list to force-inject it into the sequence and branch the generation timeline.
6. **Live 2D Embedding PCA & Float32 Weight Matrix Crystallizer**
   - **PCA 2D** runs deterministic power-iteration PCA on `wte` (`[V × dModel]`) in real time — start from scratch and watch vowels, consonants, syntax brackets, digits, and whitespace spontaneously separate into clusters.
   - **Weights** renders raw `Float32Array` tensors (`wte`, `wqkv`, `mlp.w1`, `lmHead`) as a diverging cyan/amber heatmap as AdamW carves structure out of Gaussian noise.

![Matrix, Causal Scan & Embedding PCA](assets/preview-lab.png)

---

## Architecture

GLASSBOX·LM implements a clean **GPT-2 Pre-LN** autoregressive Transformer:

```text
tokens [T] ─► wte[T, D] + wpe[T, D]
                │
                ▼  (× nLayers = 2)
          ┌───────────────────────────────────────────────────────┐
          │ x_mid = x + Wo(Concat_h(m_h · Softmax(Q_h K_h^T / √d_h) V_h)) │  ◄── Live Head Ablation Mask m_h ∈ {0,1}
          │                                                       │      & Logit Lens Hook
          │ x_out = x_mid + m_mlp · W2(GELU(W1(LayerNorm(x_mid))))│  ◄── Live MLP Bypass Mask m_mlp ∈ {0,1}
          └───────────────────────────────────────────────────────┘      & Logit Lens Hook
                │
                ▼
          LayerNorm ─► lmHead[D, V] ─► Softmax(logits / T, Top-P)
```

| Component | Implementation |
|---|---|
| Precision & Tensor Kernel | Native `Float32Array` vectorized matmul (`src/core/transformer.js`) |
| Activation | Exact Hendrycks–Gimpel tanh GELU + exact analytical backward derivative |
| Normalization | Pre-LayerNorm with exact mean/variance coupled Jacobian in backprop |
| Optimizer | AdamW ($\beta_1 = 0.9, \beta_2 = 0.95$, decoupled 2D weight decay, global L2 gradient clipping, linear warmup + cosine LR decay) |
| Checkpoints | Symmetric per-tensor int16 quantization encoded as portable JSON (`~100 KB` per model, max logit error $< 5 \times 10^{-3}$) |
| Training Thread | Non-blocking ES Module Web Worker (`src/core/worker.js`) |

---

## Mathematically Verified Backpropagation

Every single analytical gradient in the engine is checked against **central finite differences** across all parameter tensors (`wte`, `wpe`, `ln1.g`, `ln1.b`, `wqkv`, `bqkv`, `wo`, `bo`, `ln2.g`, `ln2.b`, `w1`, `b1`, `w2`, `b2`, `lnF.g`, `lnF.b`, `lmHead`), alongside strict causal-masking invariance, convergence, Logit Lens invariants, head ablation KL-divergence, and quantized checkpoint round-trip tests:

```bash
npm test
```

```text
✔ Finite-difference numerical gradient check across ALL Transformer parameter tensors
✔ Causal self-attention strictly prevents future token leakage
✔ Live training converges sharply on structured text and reduces cross-entropy loss
✔ Logit Lens, Head Ablation KL-Divergence & Head Circuit Classifier work consistently
✔ Quantized int16-base64 checkpoint export/import preserves logits with high fidelity
✔ Embedding 2D PCA returns normalized finite coordinates and valid explained variance
✔ Softmax temperature, Top-P nucleus filtering, Shannon entropy & KL divergence
```

---

## Zero-Dependency Node.js CLI

Run training, sampling, Logit Lens decoding, and head ablation directly in your terminal with Node 22+:

```bash
# Inspect Logit Lens, next-token probabilities, and attention head circuits in ANSI color
node cli.mjs inspect --model assets/ckpt-code.json --prompt "export function clamp(val"

# Perform live terminal brain surgery (ablate Layer 1, Head 0) and inspect KL shift
node cli.mjs inspect --model assets/ckpt-code.json --prompt "export function clamp(val" --ablate 1:0

# Autoregressive sampling from any checkpoint
node cli.mjs generate --model assets/ckpt-shakespeare.json --prompt "To be, or not to be, " --tokens 140 --temp 0.65

# Train a custom model from scratch on your own text file
node cli.mjs train --file path/to/corpus.txt --steps 600 --out my-model.json
```

---

## Project Structure

```text
glassbox-lm/
├── index.html                  # Semantic Observatory shell
├── style.css                   # Precision dark studio design system
├── cli.mjs                     # Zero-dependency ANSI terminal CLI
├── src/
│   ├── core/
│   │   ├── tokenizer.js        # Reproducible grapheme tokenizer with glyph labels
│   │   ├── transformer.js      # GPT-2 Pre-LN forward/backward, AdamW, Logit Lens, PCA, Head Analyzer
│   │   └── worker.js           # Non-blocking background training Web Worker
│   ├── data/
│   │   └── corpora.js          # Curated JavaScript, Shakespeare, and Systems corpora
│   ├── ui/
│   │   └── visualizers.js      # High-DPI Canvas X-Ray, Matrix, PCA 2D, Weight Heatmap, Loss & GELU strip
│   └── main.js                 # Studio controller & counterfactual Causal Scan engine
├── scripts/
│   └── pretrain.mjs            # Generates the 3 bundled quantized checkpoints
├── assets/                     # Bundled quantized models & rendered studio previews
├── tests/
│   └── engine.test.mjs         # Finite-difference autograd & mechanistic verification suite
└── .github/workflows/
    └── deploy.yml              # Automated CI tests + GitHub Pages deployment
```

---

## Run Locally

No install step or bundler required — serve the directory with any static server:

```bash
git clone https://github.com/halifaabdourahmane93-wq/glassbox-lm.git
cd glassbox-lm
npm test
python3 -m http.server 8090
# Open http://localhost:8090
```

## License

MIT — see [LICENSE](LICENSE).
