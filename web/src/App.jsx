import { useEffect, useMemo, useState } from 'react';
import { SentimentModel, wordScores } from './model.js';

const EXAMPLES = [
  'Operating profit rose to EUR 13.1 mn from EUR 8.7 mn in the corresponding period in 2007.',
  'The company reported a net loss and warned that sales would decline sharply next quarter.',
  'The board will hold its annual general meeting in Helsinki on 25 March.',
  'Shares jumped after the bank beat earnings expectations and raised its dividend.',
  'The lender cut 300 jobs as defaults increased and margins narrowed.',
];

const COLORS = { positive: 'var(--pos)', neutral: 'var(--neu)', negative: 'var(--neg)' };
const pct = (v) => `${(v * 100).toFixed(1)}%`;

export default function App() {
  const [model, setModel] = useState(null);
  const [error, setError] = useState('');
  const [tab, setTab] = useState('analyze');

  useEffect(() => {
    SentimentModel.load().then(setModel).catch((e) => setError(e.message));
  }, []);

  return (
    <div className="shell">
      <header className="top">
        <div className="brand">
          <span className="logo" aria-hidden>◆</span>
          <div>
            <h1>FinPulse</h1>
            <p>Financial news sentiment, explained word by word. Runs entirely in your browser.</p>
          </div>
        </div>
        <nav className="tabs" role="tablist">
          {[['analyze', 'Analyze'], ['batch', 'Batch'], ['model', 'Model card']].map(([id, label]) => (
            <button key={id} role="tab" aria-selected={tab === id} className={tab === id ? 'on' : ''} onClick={() => setTab(id)}>
              {label}
            </button>
          ))}
        </nav>
      </header>

      {error && <p className="error">{error}</p>}
      {!model && !error && <p className="muted">Loading model…</p>}
      {model && tab === 'analyze' && <Analyze model={model} />}
      {model && tab === 'batch' && <Batch model={model} />}
      {model && tab === 'model' && <ModelCard model={model} />}

      <footer>
        Built by <a href="https://github.com/Mohammed-Zakee">Mohammed Zakee</a> · Trained on Financial PhraseBank
        (Malo et al., 2014, CC BY-NC-SA 3.0) · Not investment advice.
      </footer>
    </div>
  );
}

function Analyze({ model }) {
  const [text, setText] = useState(EXAMPLES[0]);
  const result = useMemo(() => (text.trim() ? model.predict(text) : null), [model, text]);
  const scores = useMemo(() => (result ? wordScores(text, result.drivers) : new Map()), [text, result]);
  const maxAbs = Math.max(0.0001, ...[...scores.values()].map(Math.abs));

  return (
    <main className="grid">
      <section className="card">
        <label htmlFor="input" className="label">Headline or sentence</label>
        <textarea id="input" value={text} onChange={(e) => setText(e.target.value)} rows={5}
          placeholder="Paste a financial news sentence…" />
        <div className="chips">
          {EXAMPLES.map((ex, i) => (
            <button key={i} className="chip" onClick={() => setText(ex)}>Example {i + 1}</button>
          ))}
        </div>
        {result && (
          <>
            <h3 className="label">Why the model thinks so</h3>
            <p className="highlight">
              {text.split(/(\s+)/).map((part, i) => {
                const key = part.toLowerCase().replace(/[^\p{L}\p{N}_]/gu, '');
                const s = scores.get(key);
                if (!s) return <span key={i}>{part}</span>;
                const a = Math.min(1, Math.abs(s) / maxAbs);
                const bg = s > 0 ? `rgba(34,197,94,${0.15 + a * 0.55})` : `rgba(239,68,68,${0.15 + a * 0.55})`;
                return <mark key={i} style={{ background: bg }} title={`${s > 0 ? '+' : ''}${s.toFixed(3)}`}>{part}</mark>;
              })}
            </p>
            <p className="legend"><span className="sw pos" /> pushes positive <span className="sw neg" /> pushes negative</p>
          </>
        )}
      </section>

      <section className="card result">
        {!result ? <p className="muted">Type something to analyze.</p> : (
          <>
            <div className={`verdict ${result.label}`}>
              <span>{result.label}</span>
              <small>{pct(result.confidence)} confidence</small>
            </div>
            {model.labels.map((l) => (
              <div className="bar" key={l}>
                <span>{l}</span>
                <div className="track"><div className="fill" style={{ width: pct(result.probs[l]), background: COLORS[l] }} /></div>
                <b>{pct(result.probs[l])}</b>
              </div>
            ))}
            <h3 className="label">Top drivers</h3>
            {result.drivers.length === 0 ? (
              <p className="muted">No known financial terms found, so the model falls back on its prior (mostly neutral).</p>
            ) : (
              <ul className="drivers">
                {result.drivers.slice(0, 8).map((d) => (
                  <li key={d.term}>
                    <code>{d.term}</code>
                    <span className={d.score >= 0 ? 'up' : 'down'}>{d.score >= 0 ? '▲' : '▼'} {Math.abs(d.score).toFixed(3)}</span>
                  </li>
                ))}
              </ul>
            )}
            {result.confidence < 0.55 && <p className="note">Low confidence: treat this one as uncertain.</p>}
          </>
        )}
      </section>
    </main>
  );
}

function parseInput(raw) {
  const lines = raw.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (lines.length && /^"?(text|headline|sentence)"?\s*(,|$)/i.test(lines[0])) lines.shift();
  return lines.map((l) => {
    const m = l.match(/^"((?:[^"]|"")*)"/);
    return m ? m[1].replace(/""/g, '"') : l.split(',').length > 3 ? l : l.replace(/^"|"$/g, '');
  });
}

function Batch({ model }) {
  const [raw, setRaw] = useState(EXAMPLES.join('\n'));
  const rows = useMemo(() => parseInput(raw).slice(0, 2000).map((t) => ({ text: t, ...model.predict(t) })), [raw, model]);
  const counts = model.labels.map((l) => rows.filter((r) => r.label === l).length);
  const total = rows.length || 1;

  const onFile = async (e) => {
    const f = e.target.files?.[0];
    if (f) setRaw(await f.text());
  };

  const download = () => {
    const esc = (s) => `"${String(s).replace(/"/g, '""')}"`;
    const csv = ['text,label,confidence,positive,neutral,negative',
      ...rows.map((r) => [esc(r.text), r.label, r.confidence.toFixed(4), r.probs.positive.toFixed(4), r.probs.neutral.toFixed(4), r.probs.negative.toFixed(4)].join(','))].join('\n');
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
    a.download = 'finpulse-results.csv';
    a.click();
  };

  return (
    <main className="stack">
      <section className="card">
        <label htmlFor="batch" className="label">One sentence per line, or upload a .txt / .csv (first column = text)</label>
        <textarea id="batch" rows={7} value={raw} onChange={(e) => setRaw(e.target.value)} />
        <div className="row">
          <input type="file" accept=".txt,.csv" onChange={onFile} />
          <button className="primary" onClick={download} disabled={!rows.length}>Export CSV</button>
        </div>
      </section>
      <section className="card">
        <div className="dist" aria-label="Sentiment distribution">
          {model.labels.map((l, i) => counts[i] > 0 && (
            <div key={l} style={{ flex: counts[i], background: COLORS[l] }} title={`${l}: ${counts[i]}`}>
              {Math.round((counts[i] / total) * 100)}% {l}
            </div>
          ))}
        </div>
        <table>
          <thead><tr><th>Text</th><th>Label</th><th>Confidence</th></tr></thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                <td>{r.text}</td>
                <td><span className={`pill ${r.label}`}>{r.label}</span></td>
                <td>{pct(r.confidence)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </main>
  );
}

function ModelCard({ model }) {
  const [report, setReport] = useState(null);
  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}report.json`).then((r) => r.json()).then(setReport).catch(() => {});
  }, []);
  const m = report?.test;

  return (
    <main className="stack">
      <section className="card">
        <h2>How it works</h2>
        <p>
          A TF-IDF vectorizer (unigrams and bigrams) feeds a multinomial logistic regression, trained in Python with
          scikit-learn and tuned by 5-fold cross-validation. The weights are exported to JSON and the same maths runs
          here in JavaScript, so nothing you type leaves your browser. Because the model is linear, each word's effect
          on the answer can be shown exactly.
        </p>
      </section>
      {m && (
        <section className="card">
          <h2>Held-out test results <small className="muted">({report.n_test} sentences, 20% split)</small></h2>
          <table className="metrics">
            <thead><tr><th>Model</th><th>Accuracy</th><th>Macro F1</th></tr></thead>
            <tbody>
              <tr><td>Majority class baseline</td><td>{pct(m.majority_baseline.accuracy)}</td><td>{m.majority_baseline.macro_f1.toFixed(3)}</td></tr>
              <tr><td>TF-IDF + Complement Naive Bayes</td><td>{pct(m.complement_naive_bayes.accuracy)}</td><td>{m.complement_naive_bayes.macro_f1.toFixed(3)}</td></tr>
              <tr className="best"><td>TF-IDF + Logistic Regression (shipped)</td><td>{pct(m.tfidf_logreg.accuracy)}</td><td>{m.tfidf_logreg.macro_f1.toFixed(3)}</td></tr>
            </tbody>
          </table>
          <h3 className="label">Confusion matrix (rows = true, columns = predicted)</h3>
          <table className="cm">
            <thead><tr><th />{report.confusion_matrix.labels.map((l) => <th key={l}>{l}</th>)}</tr></thead>
            <tbody>
              {report.confusion_matrix.matrix.map((row, i) => (
                <tr key={i}><th>{report.confusion_matrix.labels[i]}</th>{row.map((v, j) => <td key={j} className={i === j ? 'diag' : ''}>{v}</td>)}</tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
      <section className="card">
        <h2>Limitations</h2>
        <ul>
          <li>Trained on about 4,800 sentences of Finnish company news in English (2004–2010); newer slang, crypto and app-review language are out of domain.</li>
          <li>A bag-of-words model misses context: sarcasm, long-range negation and comparisons can fool it.</li>
          <li>Annotators judged sentences from an investor's viewpoint, so "neutral" means "no clear effect on the share price".</li>
          <li>For learning and exploration only. Not investment advice.</li>
        </ul>
      </section>
    </main>
  );
}
