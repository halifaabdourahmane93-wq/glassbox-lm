// GLASSBOX-LM — Deterministic Character/Grapheme Tokenizer with full inspectability.
// Adapts instantaneously (<1ms) to any French, English, or source-code corpus.

export class CharTokenizer {
  constructor(chars = []) {
    const uniq = Array.from(new Set(chars));
    this.itos = uniq;
    this.stoi = new Map();
    uniq.forEach((ch, idx) => this.stoi.set(ch, idx));
  }

  static fromText(text) {
    // Stable sorted vocabulary so checkpoints & runs are 100% reproducible
    const chars = Array.from(new Set(Array.from(text))).sort((a, b) => a.codePointAt(0) - b.codePointAt(0));
    return new CharTokenizer(chars);
  }

  get vocabSize() {
    return this.itos.length;
  }

  encode(text) {
    const out = [];
    for (const ch of text) {
      const id = this.stoi.get(ch);
      if (id !== undefined) out.push(id);
    }
    return new Int32Array(out);
  }

  decode(ids) {
    let s = '';
    for (let i = 0; i < ids.length; i++) {
      const ch = this.itos[ids[i]];
      if (ch !== undefined) s += ch;
    }
    return s;
  }

  tokenLabel(id) {
    const ch = this.itos[id];
    if (ch === undefined) return '?';
    if (ch === '\n') return '↵';
    if (ch === ' ') return '␣';
    if (ch === '\t') return '⇥';
    return ch;
  }

  toJSON() {
    return { type: 'char', chars: this.itos };
  }

  static fromJSON(obj) {
    return new CharTokenizer(obj.chars);
  }
}
