// GLASSBOX-LM — Complete From-Scratch GPT-2 Pre-LN Transformer Engine in Pure JavaScript.
// Zero dependencies. Exact reverse-mode backpropagation, Causal Multi-Head Self-Attention,
// live per-head ablation (mechanistic interpretability), AdamW with global grad clipping,
// cosine learning-rate decay, nucleus (Top-P) sampling, and full activation tracing.

const SQRT_2_OVER_PI = Math.sqrt(2 / Math.PI);
const GELU_C = 0.044715;
const LN_EPS = 1e-5;

// Deterministic Mulberry32 PRNG so experiments & tests are 100% reproducible.
export function createRng(seed = 42) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

class Param {
  constructor(name, rows, cols, decay, initStd, rng) {
    this.name = name;
    this.rows = rows;
    this.cols = cols;
    this.size = rows * cols;
    this.decay = decay;
    this.data = new Float32Array(this.size);
    this.grad = new Float32Array(this.size);
    this.m = new Float32Array(this.size);
    this.v = new Float32Array(this.size);
    if (initStd > 0) {
      for (let i = 0; i < this.size; i++) this.data[i] = randn(rng) * initStd;
    } else if (initStd === -1) {
      this.data.fill(1); // LayerNorm gamma
    }
  }
}

// ---------------------------------------------------------------------------
// Fast vectorized linear algebra primitives (Float32Array)
// ---------------------------------------------------------------------------
function linearForward(x, T, I, w, b, O, out) {
  for (let t = 0; t < T; t++) {
    const xOff = t * I;
    const oOff = t * O;
    for (let o = 0; o < O; o++) out[oOff + o] = b ? b[o] : 0;
    for (let i = 0; i < I; i++) {
      const xv = x[xOff + i];
      if (xv === 0) continue;
      const wOff = i * O;
      for (let o = 0; o < O; o++) {
        out[oOff + o] += xv * w[wOff + o];
      }
    }
  }
}

function linearBackward(x, dOut, T, I, w, dW, dB, O, dX) {
  for (let t = 0; t < T; t++) {
    const xOff = t * I;
    const oOff = t * O;
    if (dB) {
      for (let o = 0; o < O; o++) dB[o] += dOut[oOff + o];
    }
    for (let i = 0; i < I; i++) {
      const xv = x[xOff + i];
      const wOff = i * O;
      let acc = 0;
      for (let o = 0; o < O; o++) {
        const dy = dOut[oOff + o];
        acc += dy * w[wOff + o];
        dW[wOff + o] += xv * dy;
      }
      dX[xOff + i] += acc;
    }
  }
}

function layerNormForward(x, T, D, gamma, beta, out, mean, rstd, xhat) {
  for (let t = 0; t < T; t++) {
    const off = t * D;
    let m = 0;
    for (let d = 0; d < D; d++) m += x[off + d];
    m /= D;
    mean[t] = m;

    let v = 0;
    for (let d = 0; d < D; d++) {
      const diff = x[off + d] - m;
      v += diff * diff;
    }
    const r = 1 / Math.sqrt(v / D + LN_EPS);
    rstd[t] = r;

    for (let d = 0; d < D; d++) {
      const xh = (x[off + d] - m) * r;
      xhat[off + d] = xh;
      out[off + d] = xh * gamma[d] + beta[d];
    }
  }
}

function layerNormBackward(dOut, xhat, rstd, T, D, gamma, dGamma, dBeta, dX) {
  for (let t = 0; t < T; t++) {
    const off = t * D;
    const r = rstd[t];
    let s1 = 0;
    let s2 = 0;
    for (let d = 0; d < D; d++) {
      const dy = dOut[off + d];
      const xh = xhat[off + d];
      dGamma[d] += dy * xh;
      dBeta[d] += dy;
      const g = dy * gamma[d];
      s1 += g;
      s2 += g * xh;
    }
    s1 /= D;
    s2 /= D;
    for (let d = 0; d < D; d++) {
      const g = dOut[off + d] * gamma[d];
      dX[off + d] += r * (g - s1 - xhat[off + d] * s2);
    }
  }
}

function geluForward(x, out, n) {
  for (let i = 0; i < n; i++) {
    const v = x[i];
    const u = SQRT_2_OVER_PI * (v + GELU_C * v * v * v);
    out[i] = 0.5 * v * (1 + Math.tanh(u));
  }
}

function geluBackward(x, dOut, dX, n) {
  for (let i = 0; i < n; i++) {
    const v = x[i];
    const v2 = v * v;
    const u = SQRT_2_OVER_PI * (v + GELU_C * v * v2);
    const th = Math.tanh(u);
    const du = SQRT_2_OVER_PI * (1 + 3 * GELU_C * v2);
    const dy = 0.5 * (1 + th) + 0.5 * v * (1 - th * th) * du;
    dX[i] = dOut[i] * dy;
  }
}

// ---------------------------------------------------------------------------
// Softmax + Temperature / Top-P (Nucleus) Sampling utilities
// ---------------------------------------------------------------------------
export function softmaxWithTemperature(logits, temperature = 1.0, topP = 1.0) {
  const V = logits.length;
  const temp = Math.max(0.05, temperature);
  let max = -Infinity;
  for (let i = 0; i < V; i++) if (logits[i] > max) max = logits[i];

  const probs = new Float32Array(V);
  let sum = 0;
  for (let i = 0; i < V; i++) {
    const e = Math.exp((logits[i] - max) / temp);
    probs[i] = e;
    sum += e;
  }
  for (let i = 0; i < V; i++) probs[i] /= sum;

  if (topP < 0.999) {
    const idx = Array.from({ length: V }, (_, i) => i).sort((a, b) => probs[b] - probs[a]);
    let cum = 0;
    let keep = 1;
    for (let k = 0; k < V; k++) {
      cum += probs[idx[k]];
      keep = k + 1;
      if (cum >= topP) break;
    }
    const mask = new Uint8Array(V);
    let newSum = 0;
    for (let k = 0; k < keep; k++) {
      mask[idx[k]] = 1;
      newSum += probs[idx[k]];
    }
    for (let i = 0; i < V; i++) probs[i] = mask[i] ? probs[i] / newSum : 0;
  }
  return probs;
}

export function klDivergence(p, q) {
  let kl = 0;
  for (let i = 0; i < p.length; i++) {
    if (p[i] > 1e-9) {
      kl += p[i] * Math.log(p[i] / Math.max(q[i], 1e-12));
    }
  }
  return Math.max(0, kl);
}

export function shannonEntropy(probs) {
  let h = 0;
  for (let i = 0; i < probs.length; i++) {
    if (probs[i] > 1e-9) h -= probs[i] * Math.log2(probs[i]);
  }
  return h;
}

// ---------------------------------------------------------------------------
// Transformer Language Model
// ---------------------------------------------------------------------------
export class TransformerLM {
  constructor(config = {}) {
    this.config = {
      vocabSize: config.vocabSize ?? 64,
      blockSize: config.blockSize ?? 48,
      dModel: config.dModel ?? 48,
      nHeads: config.nHeads ?? 4,
      nLayers: config.nLayers ?? 2,
      dFF: config.dFF ?? 128,
      seed: config.seed ?? 1337,
    };

    const { vocabSize: V, blockSize: B, dModel: D, nHeads: H, nLayers: L, dFF: F, seed } = this.config;
    if (D % H !== 0) throw new Error(`dModel (${D}) must be divisible by nHeads (${H})`);
    this.headDim = D / H;
    this.rng = createRng(seed);
    this.stepCount = 0;

    // Live per-head ablation mask: 1 = active, 0 = silenced (brain surgery!)
    this.headMask = Array.from({ length: L }, () => new Float32Array(H).fill(1));
    this.mlpMask = new Float32Array(L).fill(1);

    const std = 0.02;
    const resStd = std / Math.sqrt(2 * L);
    this.params = [];
    const add = (name, r, c, decay, init) => {
      const p = new Param(name, r, c, decay, init, this.rng);
      this.params.push(p);
      return p;
    };

    this.wte = add('wte', V, D, true, std);
    this.wpe = add('wpe', B, D, true, std);

    this.blocks = [];
    for (let l = 0; l < L; l++) {
      this.blocks.push({
        ln1G: add(`L${l}.ln1.g`, 1, D, false, -1),
        ln1B: add(`L${l}.ln1.b`, 1, D, false, 0),
        wqkv: add(`L${l}.attn.wqkv`, D, 3 * D, true, std),
        bqkv: add(`L${l}.attn.bqkv`, 1, 3 * D, false, 0),
        wo: add(`L${l}.attn.wo`, D, D, true, resStd),
        bo: add(`L${l}.attn.bo`, 1, D, false, 0),
        ln2G: add(`L${l}.ln2.g`, 1, D, false, -1),
        ln2B: add(`L${l}.ln2.b`, 1, D, false, 0),
        w1: add(`L${l}.mlp.w1`, D, F, true, std),
        b1: add(`L${l}.mlp.b`, 1, F, false, 0),
        w2: add(`L${l}.mlp.w2`, F, D, true, resStd),
        b2: add(`L${l}.mlp.b2`, 1, D, false, 0),
      });
    }

    this.lnFG = add('lnF.g', 1, D, false, -1);
    this.lnFB = add('lnF.b', 1, D, false, 0);
    this.lmHead = add('lmHead', D, V, true, std);

    this.paramCount = this.params.reduce((acc, p) => acc + p.size, 0);
  }

  zeroGrad() {
    for (const p of this.params) p.grad.fill(0);
  }

  /**
   * Forward pass over token sequence `tokens` (length T <= blockSize).
   * Returns { logits, loss, cache, trace }.
   */
  forward(tokens, targets = null, { trace = false, ignoreMasks = false } = {}) {
    const { vocabSize: V, blockSize: B, dModel: D, nHeads: H, nLayers: L, dFF: F } = this.config;
    const Dh = this.headDim;
    const scale = 1 / Math.sqrt(Dh);
    const T = Math.min(tokens.length, B);
    const seq = tokens.length > B ? tokens.slice(tokens.length - B) : tokens;

    // Token + positional embedding
    const x0 = new Float32Array(T * D);
    for (let t = 0; t < T; t++) {
      const tid = seq[t];
      const teOff = tid * D;
      const peOff = t * D;
      const oOff = t * D;
      for (let d = 0; d < D; d++) {
        x0[oOff + d] = this.wte.data[teOff + d] + this.wpe.data[peOff + d];
      }
    }

    const cache = {
      T,
      seq,
      x0,
      blocks: [],
      lnFMean: new Float32Array(T),
      lnFRstd: new Float32Array(T),
      lnFXhat: new Float32Array(T * D),
      lnFOut: new Float32Array(T * D),
    };

    const traceData = trace
      ? {
          tokens: Array.from(seq),
          attentions: [],     // [L][H] -> Float32Array(T * T)
          layerNorms: [],     // [L + 1] -> Float32Array(T) L2 norms of residual stream
          mlpEnergy: [],      // [L] -> Float32Array(F) activations at last token
          logitLens: [],      // [{ stage, probs: Float32Array(V), entropy }]
        }
      : null;

    // Project a single D-dimensional residual vector at the last token through lnF + lmHead
    const decodeResidualAtLast = (arr, stage) => {
      const off = (T - 1) * D;
      let m = 0;
      for (let d = 0; d < D; d++) m += arr[off + d];
      m /= D;
      let v = 0;
      for (let d = 0; d < D; d++) {
        const diff = arr[off + d] - m;
        v += diff * diff;
      }
      const r = 1 / Math.sqrt(v / D + LN_EPS);
      const normed = new Float32Array(D);
      for (let d = 0; d < D; d++) {
        normed[d] = (arr[off + d] - m) * r * this.lnFG.data[d] + this.lnFB.data[d];
      }
      const stageLogits = new Float32Array(V);
      linearForward(normed, 1, D, this.lmHead.data, null, V, stageLogits);
      const stageProbs = softmaxWithTemperature(stageLogits, 1.0, 1.0);
      traceData.logitLens.push({
        stage,
        probs: stageProbs,
        entropy: shannonEntropy(stageProbs),
      });
    };

    const computeRowNorms = (arr) => {
      const norms = new Float32Array(T);
      for (let t = 0; t < T; t++) {
        let s = 0;
        const off = t * D;
        for (let d = 0; d < D; d++) s += arr[off + d] * arr[off + d];
        norms[t] = Math.sqrt(s / D);
      }
      return norms;
    };

    let x = x0;
    if (trace) {
      traceData.layerNorms.push(computeRowNorms(x));
      decodeResidualAtLast(x, 'Embedding');
    }

    for (let l = 0; l < L; l++) {
      const blk = this.blocks[l];
      const ln1Mean = new Float32Array(T);
      const ln1Rstd = new Float32Array(T);
      const ln1Xhat = new Float32Array(T * D);
      const ln1Out = new Float32Array(T * D);
      layerNormForward(x, T, D, blk.ln1G.data, blk.ln1B.data, ln1Out, ln1Mean, ln1Rstd, ln1Xhat);

      const qkv = new Float32Array(T * 3 * D);
      linearForward(ln1Out, T, D, blk.wqkv.data, blk.bqkv.data, 3 * D, qkv);

      // Causal Multi-Head Self-Attention
      const attnProbs = new Float32Array(H * T * T);
      const attnCat = new Float32Array(T * D);
      const layerAttnTrace = trace ? [] : null;

      for (let h = 0; h < H; h++) {
        const hMask = ignoreMasks ? 1 : this.headMask[l][h];
        const hOff = h * Dh;
        const pBase = h * T * T;

        for (let i = 0; i < T; i++) {
          const qOff = i * 3 * D + hOff;
          const pRow = pBase + i * T;
          let maxS = -Infinity;

          for (let j = 0; j <= i; j++) {
            const kOff = j * 3 * D + D + hOff;
            let dot = 0;
            for (let d = 0; d < Dh; d++) dot += qkv[qOff + d] * qkv[kOff + d];
            const sc = dot * scale;
            attnProbs[pRow + j] = sc;
            if (sc > maxS) maxS = sc;
          }

          let sumE = 0;
          for (let j = 0; j <= i; j++) {
            const e = Math.exp(attnProbs[pRow + j] - maxS);
            attnProbs[pRow + j] = e;
            sumE += e;
          }
          for (let j = 0; j <= i; j++) attnProbs[pRow + j] /= sumE;

          if (hMask !== 0) {
            const oOff = i * D + hOff;
            for (let j = 0; j <= i; j++) {
              const p = attnProbs[pRow + j] * hMask;
              const vOff = j * 3 * D + 2 * D + hOff;
              for (let d = 0; d < Dh; d++) attnCat[oOff + d] += p * qkv[vOff + d];
            }
          }
        }
        if (trace) {
          layerAttnTrace.push(attnProbs.slice(pBase, pBase + T * T));
        }
      }

      const attnProj = new Float32Array(T * D);
      linearForward(attnCat, T, D, blk.wo.data, blk.bo.data, D, attnProj);

      const xMid = new Float32Array(T * D);
      for (let i = 0; i < T * D; i++) xMid[i] = x[i] + attnProj[i];

      const ln2Mean = new Float32Array(T);
      const ln2Rstd = new Float32Array(T);
      const ln2Xhat = new Float32Array(T * D);
      const ln2Out = new Float32Array(T * D);
      layerNormForward(xMid, T, D, blk.ln2G.data, blk.ln2B.data, ln2Out, ln2Mean, ln2Rstd, ln2Xhat);

      const ffPre = new Float32Array(T * F);
      const ffAct = new Float32Array(T * F);
      linearForward(ln2Out, T, D, blk.w1.data, blk.b1.data, F, ffPre);
      geluForward(ffPre, ffAct, T * F);

      const mlpOut = new Float32Array(T * D);
      const mMask = ignoreMasks ? 1 : this.mlpMask[l];
      if (mMask !== 0) {
        linearForward(ffAct, T, F, blk.w2.data, blk.b2.data, D, mlpOut);
      }

      const xOut = new Float32Array(T * D);
      for (let i = 0; i < T * D; i++) xOut[i] = xMid[i] + mlpOut[i] * mMask;

      cache.blocks.push({
        xIn: x,
        ln1Mean, ln1Rstd, ln1Xhat, ln1Out,
        qkv, attnProbs, attnCat,
        xMid,
        ln2Mean, ln2Rstd, ln2Xhat, ln2Out,
        ffPre, ffAct,
      });

      if (trace) {
        decodeResidualAtLast(xMid, `L${l} · Attn`);
        decodeResidualAtLast(xOut, `L${l} · MLP`);
        traceData.attentions.push(layerAttnTrace);
        traceData.layerNorms.push(computeRowNorms(xOut));
        const lastOff = (T - 1) * F;
        traceData.mlpEnergy.push(ffAct.slice(lastOff, lastOff + F));
      }

      x = xOut;
    }

    layerNormForward(x, T, D, this.lnFG.data, this.lnFB.data, cache.lnFOut, cache.lnFMean, cache.lnFRstd, cache.lnFXhat);
    const logits = new Float32Array(T * V);
    linearForward(cache.lnFOut, T, D, this.lmHead.data, null, V, logits);

    let loss = null;
    let probs = null;
    if (targets) {
      probs = new Float32Array(T * V);
      let totalLoss = 0;
      for (let t = 0; t < T; t++) {
        const off = t * V;
        let maxL = -Infinity;
        for (let v = 0; v < V; v++) if (logits[off + v] > maxL) maxL = logits[off + v];
        let sumE = 0;
        for (let v = 0; v < V; v++) {
          const e = Math.exp(logits[off + v] - maxL);
          probs[off + v] = e;
          sumE += e;
        }
        for (let v = 0; v < V; v++) probs[off + v] /= sumE;
        const pTgt = Math.max(1e-12, probs[off + targets[t]]);
        totalLoss -= Math.log(pTgt);
      }
      loss = totalLoss / T;
      cache.probs = probs;
      cache.targets = targets;
    }

    return { logits, loss, cache, trace: traceData };
  }

  /**
   * Exact reverse-mode backpropagation accumulating gradients into every Param.grad.
   */
  backward(cache, lossScale = 1.0) {
    const { vocabSize: V, dModel: D, nHeads: H, nLayers: L, dFF: F } = this.config;
    const { T, seq, probs, targets } = cache;
    const Dh = this.headDim;
    const scale = 1 / Math.sqrt(Dh);

    // Cross-entropy gradient: (probs - one_hot) / T * lossScale
    const dLogits = new Float32Array(T * V);
    const invT = lossScale / T;
    for (let t = 0; t < T; t++) {
      const off = t * V;
      const tgt = targets[t];
      for (let v = 0; v < V; v++) {
        dLogits[off + v] = (probs[off + v] - (v === tgt ? 1 : 0)) * invT;
      }
    }

    const dLnFOut = new Float32Array(T * D);
    linearBackward(cache.lnFOut, dLogits, T, D, this.lmHead.data, this.lmHead.grad, null, V, dLnFOut);

    let dX = new Float32Array(T * D);
    layerNormBackward(dLnFOut, cache.lnFXhat, cache.lnFRstd, T, D, this.lnFG.data, this.lnFG.grad, this.lnFB.grad, dX);

    // Backprop through Transformer blocks in reverse
    for (let l = L - 1; l >= 0; l--) {
      const blk = this.blocks[l];
      const bc = cache.blocks[l];
      const mMask = this.mlpMask[l];

      // Residual split at xOut = xMid + mlpOut * mMask
      const dXMid = new Float32Array(dX);
      if (mMask !== 0) {
        const dMlpOut = mMask === 1 ? dX : dX.map((v) => v * mMask);
        const dFfAct = new Float32Array(T * F);
        linearBackward(bc.ffAct, dMlpOut, T, F, blk.w2.data, blk.w2.grad, blk.b2.grad, D, dFfAct);

        const dFfPre = new Float32Array(T * F);
        geluBackward(bc.ffPre, dFfAct, dFfPre, T * F);

        const dLn2Out = new Float32Array(T * D);
        linearBackward(bc.ln2Out, dFfPre, T, D, blk.w1.data, blk.w1.grad, blk.b1.grad, F, dLn2Out);

        layerNormBackward(dLn2Out, bc.ln2Xhat, bc.ln2Rstd, T, D, blk.ln2G.data, blk.ln2G.grad, blk.ln2B.grad, dXMid);
      }

      // Residual split at xMid = xIn + attnProj
      const dXIn = new Float32Array(dXMid);
      const dAttnCat = new Float32Array(T * D);
      linearBackward(bc.attnCat, dXMid, T, D, blk.wo.data, blk.wo.grad, blk.bo.grad, D, dAttnCat);

      const dQkv = new Float32Array(T * 3 * D);
      const dP = new Float32Array(T);
      const dS = new Float32Array(T);

      for (let h = 0; h < H; h++) {
        const hMask = this.headMask[l][h];
        if (hMask === 0) continue;
        const hOff = h * Dh;
        const pBase = h * T * T;

        for (let i = 0; i < T; i++) {
          const oOff = i * D + hOff;
          const pRow = pBase + i * T;
          let dot = 0;

          for (let j = 0; j <= i; j++) {
            const p = bc.attnProbs[pRow + j];
            const vOff = j * 3 * D + 2 * D + hOff;
            let acc = 0;
            for (let d = 0; d < Dh; d++) {
              const doVal = dAttnCat[oOff + d] * hMask;
              acc += doVal * bc.qkv[vOff + d];
              dQkv[vOff + d] += p * doVal;
            }
            dP[j] = acc;
            dot += p * acc;
          }

          const qOff = i * 3 * D + hOff;
          for (let j = 0; j <= i; j++) {
            const ds = bc.attnProbs[pRow + j] * (dP[j] - dot) * scale;
            dS[j] = ds;
            const kOff = j * 3 * D + D + hOff;
            for (let d = 0; d < Dh; d++) {
              dQkv[qOff + d] += ds * bc.qkv[kOff + d];
              dQkv[kOff + d] += ds * bc.qkv[qOff + d];
            }
          }
        }
      }

      const dLn1Out = new Float32Array(T * D);
      linearBackward(bc.ln1Out, dQkv, T, D, blk.wqkv.data, blk.wqkv.grad, blk.bqkv.grad, 3 * D, dLn1Out);
      layerNormBackward(dLn1Out, bc.ln1Xhat, bc.ln1Rstd, T, D, blk.ln1G.data, blk.ln1G.grad, blk.ln1B.grad, dXIn);

      dX = dXIn;
    }

    // Scatter gradients into token & positional embedding tables
    for (let t = 0; t < T; t++) {
      const teOff = seq[t] * D;
      const peOff = t * D;
      const xOff = t * D;
      for (let d = 0; d < D; d++) {
        const g = dX[xOff + d];
        this.wte.grad[teOff + d] += g;
        this.wpe.grad[peOff + d] += g;
      }
    }
  }

  /**
   * AdamW optimizer step with global gradient norm clipping.
   * Returns { gradNorm, layerGradNorms }.
   */
  stepAdamW({ lr = 3e-3, beta1 = 0.9, beta2 = 0.95, eps = 1e-8, weightDecay = 0.01, gradClip = 1.0 } = {}) {
    this.stepCount++;
    let normSq = 0;
    const layerSq = new Float32Array(this.config.nLayers + 2); // [emb, L0, L1..., head]

    for (const p of this.params) {
      let s = 0;
      const g = p.grad;
      for (let i = 0; i < p.size; i++) s += g[i] * g[i];
      normSq += s;
      if (p.name === 'wte' || p.name === 'wpe') layerSq[0] += s;
      else if (p.name.startsWith('L')) {
        const idx = parseInt(p.name.slice(1), 10);
        layerSq[idx + 1] += s;
      } else layerSq[layerSq.length - 1] += s;
    }

    const gradNorm = Math.sqrt(normSq);
    const clipScale = gradNorm > gradClip ? gradClip / gradNorm : 1.0;
    const bc1 = 1 - Math.pow(beta1, this.stepCount);
    const bc2 = 1 - Math.pow(beta2, this.stepCount);

    for (const p of this.params) {
      const w = p.data, g = p.grad, m = p.m, v = p.v;
      const wd = p.decay ? lr * weightDecay : 0;
      for (let i = 0; i < p.size; i++) {
        const gi = g[i] * clipScale;
        const mi = beta1 * m[i] + (1 - beta1) * gi;
        const vi = beta2 * v[i] + (1 - beta2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        const mHat = mi / bc1;
        const vHat = vi / bc2;
        w[i] -= lr * (mHat / (Math.sqrt(vHat) + eps)) + wd * w[i];
      }
    }

    return {
      gradNorm,
      layerGradNorms: Array.from(layerSq, (s) => Math.sqrt(s)),
    };
  }

  /**
   * Perform one mini-batch training step on an Int32Array corpus.
   */
  trainStep(corpusIds, { batchSize = 4, lr = 4e-3, weightDecay = 0.01 } = {}) {
    const B = this.config.blockSize;
    const maxStart = corpusIds.length - B - 1;
    if (maxStart <= 0) throw new Error('Corpus is shorter than blockSize + 1');

    this.zeroGrad();
    let totalLoss = 0;
    const invBatch = 1 / batchSize;

    for (let b = 0; b < batchSize; b++) {
      const start = Math.floor(this.rng() * maxStart);
      const x = corpusIds.subarray(start, start + B);
      const y = corpusIds.subarray(start + 1, start + B + 1);
      const { loss, cache } = this.forward(x, y, { trace: false });
      totalLoss += loss;
      this.backward(cache, invBatch);
    }

    const opt = this.stepAdamW({ lr, weightDecay });
    const loss = totalLoss * invBatch;
    return { loss, perplexity: Math.exp(Math.min(12, loss)), ...opt };
  }

  /**
   * Inspect next-token distribution & optionally compute live ablation KL-divergence
   * vs the un-ablated baseline model.
   */
  inspectNext(tokens, { temperature = 0.85, topP = 0.92 } = {}) {
    const { logits, trace } = this.forward(tokens, null, { trace: true, ignoreMasks: false });
    const V = this.config.vocabSize;
    const T = trace.tokens.length;
    const lastLogits = logits.subarray((T - 1) * V, T * V);
    const probs = softmaxWithTemperature(lastLogits, temperature, topP);
    const entropy = shannonEntropy(probs);

    const anyAblated =
      this.headMask.some((arr) => arr.some((v) => v === 0)) ||
      this.mlpMask.some((v) => v === 0);

    let klShift = 0;
    let baselineProbs = probs;
    if (anyAblated) {
      const base = this.forward(tokens, null, { trace: false, ignoreMasks: true });
      const baseLogits = base.logits.subarray((T - 1) * V, T * V);
      baselineProbs = softmaxWithTemperature(baseLogits, temperature, topP);
      // Measure true distributional KL on full un-truncated softmax (no Top-P zero artifacts)
      const fullBase = softmaxWithTemperature(baseLogits, temperature, 1.0);
      const fullAbl = softmaxWithTemperature(lastLogits, temperature, 1.0);
      klShift = klDivergence(fullBase, fullAbl);
    }

    return {
      logits: Float32Array.from(lastLogits),
      probs,
      baselineProbs,
      entropy,
      klShift,
      trace,
    };
  }

  sampleFromProbs(probs, rng = Math.random) {
    let r = rng();
    for (let i = 0; i < probs.length; i++) {
      r -= probs[i];
      if (r <= 0) return i;
    }
    return probs.length - 1;
  }

  /**
   * Generate `maxNewTokens` characters autoregressively from `promptIds`.
   */
  generate(promptIds, { maxNewTokens = 120, temperature = 0.85, topP = 0.92, rng = Math.random } = {}) {
    const ids = Array.from(promptIds);
    const B = this.config.blockSize;
    const V = this.config.vocabSize;
    for (let s = 0; s < maxNewTokens; s++) {
      const ctx = ids.length > B ? ids.slice(ids.length - B) : ids;
      const { logits } = this.forward(ctx, null, { trace: false });
      const last = logits.subarray((ctx.length - 1) * V, ctx.length * V);
      const probs = softmaxWithTemperature(last, temperature, topP);
      ids.push(this.sampleFromProbs(probs, rng));
    }
    return ids;
  }

  /**
   * Automated Mechanistic Interpretability: classify each attention head's emergent
   * circuit behavior from its causal attention matrix.
   */
  analyzeHeads(trace) {
    if (!trace) return [];
    const T = trace.tokens.length;
    const out = [];
    for (let l = 0; l < this.config.nLayers; l++) {
      for (let h = 0; h < this.config.nHeads; h++) {
        const mat = trace.attentions[l][h];
        let prevScore = 0;
        let selfScore = 0;
        let bosScore = 0;
        let localScore = 0;
        let entropySum = 0;
        let count = 0;

        for (let i = 1; i < T; i++) {
          const row = i * T;
          prevScore += mat[row + (i - 1)];
          selfScore += mat[row + i];
          bosScore += mat[row];
          let loc = 0;
          for (let j = Math.max(0, i - 3); j <= i; j++) loc += mat[row + j];
          localScore += loc;
          let ent = 0;
          for (let j = 0; j <= i; j++) {
            const p = mat[row + j];
            if (p > 1e-9) ent -= p * Math.log2(p);
          }
          entropySum += ent;
          count++;
        }

        const n = Math.max(1, count);
        prevScore /= n;
        selfScore /= n;
        bosScore /= n;
        localScore /= n;
        const meanEntropy = entropySum / n;

        let role = 'Contextual';
        let color = 'cyan';
        if (prevScore > 0.32) {
          role = 'Prev-Token';
          color = 'amber';
        } else if (selfScore > 0.36) {
          role = 'Self-Focus';
          color = 'emerald';
        } else if (bosScore > 0.32) {
          role = 'Anchor / BOS';
          color = 'rose';
        } else if (localScore > 0.72) {
          role = 'Local N-Gram';
          color = 'amber';
        } else if (meanEntropy > 2.2) {
          role = 'Broad Context';
          color = 'cyan';
        }

        out.push({
          layer: l,
          head: h,
          active: this.headMask[l][h] > 0.5,
          role,
          color,
          entropy: meanEntropy,
          scores: { prevScore, selfScore, bosScore, localScore },
        });
      }
    }
    return out;
  }

  /**
   * Deterministic 2D Power-Iteration PCA on the Token Embedding Matrix `wte` [V, D].
   * Lets the user watch vowels, digits, brackets, and punctuation self-organize live!
   */
  computeEmbeddingPCA(iters = 16) {
    const V = this.config.vocabSize;
    const D = this.config.dModel;
    const w = this.wte.data;

    // Mean-center embeddings
    const mean = new Float32Array(D);
    for (let i = 0; i < V; i++) {
      const off = i * D;
      for (let d = 0; d < D; d++) mean[d] += w[off + d];
    }
    for (let d = 0; d < D; d++) mean[d] /= V;

    const centered = new Float32Array(V * D);
    for (let i = 0; i < V; i++) {
      const off = i * D;
      for (let d = 0; d < D; d++) centered[off + d] = w[off + d] - mean[d];
    }

    // Helper: v <- (C^T C) v / ||...||
    const matVecCov = (vec) => {
      const tmp = new Float32Array(V);
      for (let i = 0; i < V; i++) {
        let s = 0;
        const off = i * D;
        for (let d = 0; d < D; d++) s += centered[off + d] * vec[d];
        tmp[i] = s;
      }
      const res = new Float32Array(D);
      for (let i = 0; i < V; i++) {
        const ti = tmp[i];
        const off = i * D;
        for (let d = 0; d < D; d++) res[d] += centered[off + d] * ti;
      }
      return res;
    };

    const normalize = (v) => {
      let n = 0;
      for (let d = 0; d < D; d++) n += v[d] * v[d];
      n = Math.sqrt(n) || 1;
      for (let d = 0; d < D; d++) v[d] /= n;
      return n;
    };

    // PC1 (deterministic seed vector so orientation stays stable across live updates)
    let pc1 = new Float32Array(D);
    for (let d = 0; d < D; d++) pc1[d] = Math.cos(d * 0.73 + 0.3);
    normalize(pc1);
    let eig1 = 0;
    for (let it = 0; it < iters; it++) {
      pc1 = matVecCov(pc1);
      eig1 = normalize(pc1);
    }
    // Canonical sign: make largest-magnitude component positive so chart never mirrors
    let maxIdx1 = 0;
    for (let d = 1; d < D; d++) if (Math.abs(pc1[d]) > Math.abs(pc1[maxIdx1])) maxIdx1 = d;
    if (pc1[maxIdx1] < 0) for (let d = 0; d < D; d++) pc1[d] = -pc1[d];

    // PC2 orthogonalized against PC1
    let pc2 = new Float32Array(D);
    for (let d = 0; d < D; d++) pc2[d] = Math.sin(d * 1.17 + 0.9);
    normalize(pc2);
    let eig2 = 0;
    for (let it = 0; it < iters; it++) {
      pc2 = matVecCov(pc2);
      let proj = 0;
      for (let d = 0; d < D; d++) proj += pc2[d] * pc1[d];
      for (let d = 0; d < D; d++) pc2[d] -= proj * pc1[d];
      eig2 = normalize(pc2);
    }
    let maxIdx2 = 0;
    for (let d = 1; d < D; d++) if (Math.abs(pc2[d]) > Math.abs(pc2[maxIdx2])) maxIdx2 = d;
    if (pc2[maxIdx2] < 0) for (let d = 0; d < D; d++) pc2[d] = -pc2[d];

    // Total variance
    let totalVar = 0;
    for (let i = 0; i < centered.length; i++) totalVar += centered[i] * centered[i];

    // Project every token to normalized 2D coordinates
    const points = [];
    let maxR = 1e-6;
    for (let i = 0; i < V; i++) {
      const off = i * D;
      let x = 0, y = 0;
      for (let d = 0; d < D; d++) {
        x += centered[off + d] * pc1[d];
        y += centered[off + d] * pc2[d];
      }
      maxR = Math.max(maxR, Math.abs(x), Math.abs(y));
      points.push({ id: i, x, y });
    }
    for (const pt of points) {
      pt.x /= maxR;
      pt.y /= maxR;
    }

    return {
      points,
      explainedRatio: totalVar > 0 ? Math.min(1, (eig1 + eig2) / totalVar) : 0,
    };
  }

  /**
   * Extract a compact weight matrix snapshot for live heatmap visualization.
   */
  getWeightMatrix(name = 'L0.attn.wqkv') {
    const p = this.params.find((x) => x.name === name) ?? this.wte;
    return { name: p.name, rows: p.rows, cols: p.cols, data: p.data };
  }

  /**
   * Serialize weights compactly using quantized Float16-like precision (int16 scaled)
   * or raw Float32 for fast portable JSON checkpoints.
   */
  exportCheckpoint(tokenizer, meta = {}) {
    const weights = {};
    for (const p of this.params) {
      // Compact 16-bit symmetric quantization per tensor (~4x smaller than JSON floats, <0.0005 error)
      let maxAbs = 0;
      for (let i = 0; i < p.size; i++) {
        const a = Math.abs(p.data[i]);
        if (a > maxAbs) maxAbs = a;
      }
      const scale = maxAbs > 0 ? maxAbs / 32767 : 1;
      const q = new Int16Array(p.size);
      for (let i = 0; i < p.size; i++) q[i] = Math.round(p.data[i] / scale);
      const bytes = new Uint8Array(q.buffer);
      let bin = '';
      for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
      weights[p.name] = { scale, b64: btoa(bin) };
    }
    return {
      format: 'glassbox-lm-v1',
      config: this.config,
      stepCount: this.stepCount,
      tokenizer: tokenizer.toJSON(),
      meta,
      weights,
    };
  }

  static importCheckpoint(ckpt, TokenizerClass) {
    const tokenizer = TokenizerClass.fromJSON(ckpt.tokenizer);
    const model = new TransformerLM(ckpt.config);
    model.stepCount = ckpt.stepCount ?? 0;
    for (const p of model.params) {
      const w = ckpt.weights[p.name];
      if (!w) continue;
      const bin = atob(w.b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const q = new Int16Array(bytes.buffer);
      for (let i = 0; i < p.size; i++) p.data[i] = q[i] * w.scale;
    }
    return { model, tokenizer, meta: ckpt.meta ?? {} };
  }
}
