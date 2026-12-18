// In-browser inference for the TF-IDF + logistic regression model exported by ml/train.py.
// Mirrors scikit-learn's TfidfVectorizer (lowercase, token_pattern \b\w\w+\b,
// word n-grams, sublinear tf, l2 norm) and LogisticRegression (multinomial softmax).

const TOKEN_RE = /[\p{L}\p{N}\p{M}_]{2,}/gu;

export function tokenize(text) {
  return (text.toLowerCase().match(TOKEN_RE) || []);
}

export class SentimentModel {
  constructor(json) {
    this.labels = json.labels;
    this.coef = json.coef;
    this.intercept = json.intercept;
    this.idf = json.idf;
    this.ngram = json.ngram_range;
    this.metrics = json.metrics;
    this.baseline = json.baseline;
    this.nTrain = json.n_train;
    this.index = new Map(json.terms.map((t, i) => [t, i]));
  }

  static async load(url = `${(import.meta.env?.BASE_URL ?? "/")}model.json`) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Could not load model (${res.status})`);
    return new SentimentModel(await res.json());
  }

  // Returns sparse tf-idf vector as Map<featureIndex, weight> plus the n-grams found.
  vectorize(text) {
    const tokens = tokenize(text);
    const counts = new Map();
    const [lo, hi] = this.ngram;
    for (let n = lo; n <= hi; n++) {
      for (let i = 0; i + n <= tokens.length; i++) {
        const gram = tokens.slice(i, i + n).join(' ');
        const idx = this.index.get(gram);
        if (idx !== undefined) counts.set(idx, (counts.get(idx) || 0) + 1);
      }
    }
    const vec = new Map();
    let norm = 0;
    for (const [idx, c] of counts) {
      const w = (1 + Math.log(c)) * this.idf[idx];
      vec.set(idx, w);
      norm += w * w;
    }
    norm = Math.sqrt(norm) || 1;
    for (const [idx, w] of vec) vec.set(idx, w / norm);
    return vec;
  }

  predict(text) {
    const vec = this.vectorize(text);
    const logits = this.intercept.slice();
    for (const [idx, w] of vec) {
      for (let k = 0; k < logits.length; k++) logits[k] += w * this.coef[k][idx];
    }
    const max = Math.max(...logits);
    const exps = logits.map((l) => Math.exp(l - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((e) => e / sum);
    const top = probs.indexOf(Math.max(...probs));

    // Explanation: contribution of each feature to (positive - negative) evidence.
    const terms = [...this.index.keys()];
    const pos = this.labels.indexOf('positive');
    const neg = this.labels.indexOf('negative');
    const drivers = [...vec].map(([idx, w]) => ({
      term: terms[idx],
      score: w * (this.coef[pos][idx] - this.coef[neg][idx]),
      toward: this.labels[argmax(this.coef.map((row) => row[idx]))],
    })).sort((a, b) => Math.abs(b.score) - Math.abs(a.score));

    return {
      label: this.labels[top],
      confidence: probs[top],
      probs: Object.fromEntries(this.labels.map((l, i) => [l, probs[i]])),
      drivers,
      known: vec.size,
    };
  }
}

function argmax(arr) {
  let best = 0;
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[best]) best = i;
  return best;
}

// Per-word score for highlighting the original text (unigram + bigram share).
export function wordScores(text, drivers) {
  const map = new Map();
  for (const d of drivers) {
    const parts = d.term.split(' ');
    for (const p of parts) map.set(p, (map.get(p) || 0) + d.score / parts.length);
  }
  return map;
}
