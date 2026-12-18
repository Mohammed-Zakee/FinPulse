<div align="center">

# ◆ FinPulse

**Explainable financial-news sentiment analysis that runs entirely in your browser.**

[![Live demo](https://img.shields.io/badge/Live_demo-FinPulse-3B82F6?style=for-the-badge&logo=githubpages&logoColor=white)](https://mohammed-zakee.github.io/FinPulse/)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![Vite](https://img.shields.io/badge/Vite-646CFF?style=for-the-badge&logo=vite&logoColor=white)

<img src="docs/analyze.png" alt="FinPulse analyzing a headline with word-level highlights" width="90%" />

</div>

## What it does

Paste a financial news sentence and FinPulse tells you whether it reads as **positive, neutral or negative for investors**, how confident it is, and **which words pushed it there**.

- **Analyze:** one sentence, with probability bars and words highlighted green or red by their effect on the answer
- **Batch:** paste many lines or upload a `.txt` / `.csv`, see the sentiment mix and export the results as CSV
- **Model card:** test scores against baselines, a confusion matrix and the model's known limits

Nothing you type is sent to a server. The model is a 218 KB JSON file and the maths runs in JavaScript.

## Results

Held-out test set: 968 sentences (a stratified 20% split, never seen during training or tuning).

| Model | Accuracy | Macro F1 |
| :--- | ---: | ---: |
| Majority class baseline | 59.4% | 0.248 |
| TF-IDF + Complement Naive Bayes | 73.5% | 0.666 |
| **TF-IDF + Logistic Regression (shipped)** | **74.6%** | **0.710** |

Hyperparameters (n-gram range, vocabulary size, regularisation) were picked by 5-fold cross-validation on the training split only (CV macro F1 0.730). Exact duplicate sentences were removed before splitting so none leak into the test set.

## How it works

```
Financial PhraseBank ──► ml/train.py ──► web/public/model.json ──► web/src/model.js ──► React UI
 (4,838 sentences)      scikit-learn      vocabulary, IDF,          same TF-IDF + softmax
                        TF-IDF + LogReg   coefficients              maths in the browser
```

1. **Train (Python).** `TfidfVectorizer` (unigrams + bigrams, sublinear TF) feeds a class-balanced multinomial `LogisticRegression`.
2. **Export.** The vocabulary, IDF weights and coefficients are written to JSON.
3. **Infer (JavaScript).** `model.js` re-implements tokenisation, TF-IDF, L2 normalisation and softmax. A parity test (`npm test`) checks that the browser gives the **same label on 200/200 test sentences** as scikit-learn, with probabilities matching to 4 decimal places.
4. **Explain.** Because the model is linear, each n-gram's contribution is exactly `tfidf weight × (positive coef − negative coef)`, which drives the highlights and the "top drivers" list.

<p align="center">
  <img src="docs/batch.png" alt="Batch mode" width="49%" />
  <img src="docs/model-card.png" alt="Model card" width="49%" />
</p>

## Run it locally

```bash
# 1. Train (optional: a trained model.json is already committed)
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r ml/requirements.txt
python ml/download_data.py
python ml/train.py

# 2. Web app
cd web
npm install
npm test        # browser model vs scikit-learn parity check
npm run dev     # http://localhost:5173
```

## Project structure

```
ml/
  download_data.py   fetches Financial PhraseBank v1.0
  train.py           trains, evaluates, exports model.json + report.json
web/
  public/model.json  exported weights
  src/model.js       in-browser TF-IDF + logistic regression
  src/App.jsx        Analyze / Batch / Model card views
  src/parity.test.mjs
.github/workflows/pages.yml   builds, tests and deploys to GitHub Pages
```

## Limitations

- About 4,800 sentences of English-language Finnish company news (2004–2010). Crypto, social media and app-review language is out of domain.
- Bag-of-words models miss context: sarcasm, long-range negation and comparisons can fool it, and some words pick up dataset quirks (for example "quarter" leans negative).
- "Neutral" means *no clear effect on the share price* from an investor's viewpoint, which is how the annotators labelled the data.
- Built for learning and exploration. **Not investment advice.**

## Next steps

- Fine-tune a small transformer (for example FinBERT) and compare it with this baseline
- Add a Sri Lankan market news test set to measure domain shift

## Data and licence

Code: [MIT](LICENSE). Trained on **Financial PhraseBank v1.0**: P. Malo, A. Sinha, P. Korhonen, J. Wallenius and P. Takala, "Good debt or bad debt: Detecting semantic orientations in economic texts", *Journal of the Association for Information Science and Technology*, 65(4), 2014. The dataset and the derived weights are CC BY-NC-SA 3.0 (non-commercial). The raw dataset is not stored in this repo.

---

Built by [Mohammed Zakee](https://github.com/Mohammed-Zakee) · [Portfolio](https://mohammed-zakee.github.io/Portfolio/)
