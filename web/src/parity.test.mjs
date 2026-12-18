// Checks the browser model reproduces scikit-learn's probabilities.
// Run: node src/parity.test.mjs   (from web/)
import { readFileSync } from 'node:fs';
import { SentimentModel } from './model.js';

const model = new SentimentModel(JSON.parse(readFileSync(new URL('../public/model.json', import.meta.url))));
const fixtures = JSON.parse(readFileSync(new URL('./__fixtures__.json', import.meta.url)));

let maxDiff = 0, sameLabel = 0;
for (const f of fixtures) {
  const out = model.predict(f.text);
  const p = model.labels.map((l) => out.probs[l]);
  p.forEach((v, i) => { maxDiff = Math.max(maxDiff, Math.abs(v - f.probs[i])); });
  if (p.indexOf(Math.max(...p)) === f.probs.indexOf(Math.max(...f.probs))) sameLabel++;
}
console.log(`label agreement ${sameLabel}/${fixtures.length}, max prob diff ${maxDiff.toFixed(4)}`);
if (sameLabel !== fixtures.length || maxDiff > 0.01) process.exit(1);
