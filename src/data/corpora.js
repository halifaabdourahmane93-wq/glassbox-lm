// GLASSBOX-LM — Curated English & Code training corpora engineered so a ~40K-parameter
// Transformer rapidly develops interpretable attention circuits (bracket matching,
// word boundaries, poetic meter, and induction patterns).

export const CORPORA = {
  code: {
    id: 'code',
    name: 'JavaScript & Systems',
    short: 'JavaScript',
    defaultPrompt: 'export function compute(nodes, ',
    checkpoint: 'assets/ckpt-code.json',
    description: 'Algorithms, ring buffers, LRU caches, and clean systems primitives in JavaScript.',
    text: `export function binarySearch(sorted, target) {
  let low = 0;
  let high = sorted.length - 1;
  while (low <= high) {
    const mid = (low + high) >>> 1;
    const value = sorted[mid];
    if (value === target) return mid;
    if (value < target) low = mid + 1;
    else high = mid - 1;
  }
  return -1;
}

export function softmax(logits, temp = 1.0) {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > max) max = logits[i];
  }
  const out = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const exp = Math.exp((logits[i] - max) / temp);
    out[i] = exp;
    sum += exp;
  }
  for (let i = 0; i < logits.length; i++) {
    out[i] /= sum;
  }
  return out;
}

export class RingBuffer {
  constructor(capacity) {
    this.capacity = capacity;
    this.buffer = new Float32Array(capacity);
    this.head = 0;
    this.size = 0;
  }

  push(value) {
    this.buffer[this.head] = value;
    this.head = (this.head + 1) % this.capacity;
    if (this.size < this.capacity) this.size++;
  }

  mean() {
    if (this.size === 0) return 0;
    let total = 0;
    for (let i = 0; i < this.size; i++) {
      total += this.buffer[i];
    }
    return total / this.size;
  }
}

export function dotProduct(vecA, vecB) {
  let acc = 0;
  const len = Math.min(vecA.length, vecB.length);
  for (let i = 0; i < len; i++) {
    acc += vecA[i] * vecB[i];
  }
  return acc;
}

export function clamp(value, min, max) {
  if (value < min) return min;
  if (value > max) return max;
  return value;
}

export function compute(nodes, weights) {
  const result = [];
  for (let i = 0; i < nodes.length; i++) {
    const node = nodes[i];
    const score = dotProduct(node.vector, weights);
    result.push({ id: node.id, score: clamp(score, 0, 1) });
  }
  return result.sort((a, b) => b.score - a.score);
}

export function createCache(limit = 64) {
  const store = new Map();
  return {
    get(key) {
      if (!store.has(key)) return null;
      const value = store.get(key);
      store.delete(key);
      store.set(key, value);
      return value;
    },
    set(key, value) {
      if (store.has(key)) store.delete(key);
      store.set(key, value);
      if (store.size > limit) {
        const oldest = store.keys().next().value;
        store.delete(oldest);
      }
    },
  };
}

export async function runPipeline(tasks, concurrency = 4) {
  const results = new Array(tasks.length);
  let cursor = 0;
  async function worker() {
    while (cursor < tasks.length) {
      const index = cursor++;
      results[index] = await tasks[index]();
    }
  }
  const pool = [];
  for (let i = 0; i < concurrency; i++) {
    pool.push(worker());
  }
  await Promise.all(pool);
  return results;
}

export function hashString(input) {
  let hash = 2166136261;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

export function lerp(start, end, alpha) {
  return start + (end - start) * clamp(alpha, 0, 1);
}

export function transpose(matrix, rows, cols) {
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      out[c * rows + r] = matrix[r * cols + c];
    }
  }
  return out;
}
`,
  },

  shakespeare: {
    id: 'shakespeare',
    name: 'Classic Verse',
    short: 'Shakespeare',
    defaultPrompt: 'To be, or not to be, ',
    checkpoint: 'assets/ckpt-shakespeare.json',
    description: 'Classic English dramatic verse: iambic rhythm, speaker cues, and rich punctuation.',
    text: `HAMLET:
To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles,
And by opposing end them. To die, to sleep,
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to.

PROSPERO:
Our revels now are ended. These our actors,
As I foretold you, were all spirits and
Are melted into air, into thin air:
And, like the baseless fabric of this vision,
The cloud-capp'd towers, the gorgeous palaces,
The solemn temples, the great globe itself,
Yea, all which it inherit, shall dissolve
And, like this insubstantial pageant faded,
Leave not a rack behind. We are such stuff
As dreams are made on, and our little life
Is rounded with a sleep.

HORATIO:
Now cracks a noble heart. Good night, sweet prince,
And flights of angels sing thee to thy rest!
Look, the morn, in russet mantle clad,
Walks o'er the dew of yon high eastward hill.

MACBETH:
Tomorrow, and tomorrow, and tomorrow,
Creeps in this petty pace from day to day
To the last syllable of recorded time,
And all our yesterdays have lighted fools
The way to dusty death. Out, out, brief candle!
Life's but a walking shadow, a poor player
That struts and frets his hour upon the stage
And then is heard no more.

JULIET:
What's in a name? That which we call a rose
By any other word would smell as sweet.
Good night, good night! Parting is such sweet sorrow,
That I shall say good night till it be morrow.

PROSPERO:
We are such stuff as dreams are made on;
Let your indulgence set me free.
Now my charms are all o'erthrown,
And what strength I have's mine own.
`,
  },

  manifesto: {
    id: 'manifesto',
    name: 'Systems & AI Manifesto',
    short: 'Systems',
    defaultPrompt: 'A transparent system reveals ',
    checkpoint: 'assets/ckpt-manifesto.json',
    description: 'Principles of mechanistic interpretability, neural circuits, and clean systems engineering.',
    text: `A transparent system reveals its mechanics down to the very last bit.
Hidden complexity breeds illusion; clarity breeds mastery.
To truly understand a machine, open the chassis and trace every signal.

A neural network is not an opaque oracle or magic box.
It is a living geometry of matrices, gradients, and attention heads.
Each attention head learns a specialized circuit inside the residual stream.
One head copies context, another aligns syntax, a third anchors structure.

Backpropagation flows backward through time to correct every parameter.
Out of raw cross-entropy loss, structure crystallizes from Gaussian noise.
Token embeddings self-organize spontaneously into semantic constellations.
Vowels cluster together, brackets pair up, and grammar emerges from geometry.

Great software is fast, verifiable, readable, and free of needless bloat.
Every millisecond shaved brings the instrument closer to human thought.
Measurement replaces belief; finite-difference proof replaces vague intuition.

Reading the Logit Lens lets you watch a model change its mind layer by layer.
Ablating a single attention head tests causal necessity in real time.
A transparent system reveals how intelligence emerges from simple linear algebra.
When internal geometry becomes visible, engineering becomes an exact art.
`,
  },
};

export const CORPUS_ORDER = ['code', 'shakespeare', 'manifesto'];
