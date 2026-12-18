"""
FinPulse - train a financial-news sentiment classifier and export it for the browser.

Model: TF-IDF (word unigrams + bigrams) -> multinomial logistic regression.
Data:  Financial PhraseBank v1.0 (Malo et al., 2014), Sentences_50Agree.txt.

Why a linear model? It is small enough to run fully in the browser (no server),
and every prediction can be explained exactly: each word's contribution is
tfidf_weight * class_coefficient, which the web app shows as highlights.

Usage:
    python ml/download_data.py          # fetches FinancialPhraseBank into data/
    python ml/train.py                  # trains, evaluates, writes web/public/model.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "Sentences_50Agree.txt"
OUT_MODEL = ROOT / "web" / "public" / "model.json"
OUT_REPORT = ROOT / "ml" / "report.json"
LABELS = ["negative", "neutral", "positive"]
SEED = 42

# Same rule is re-implemented in web/src/model.js - keep them in sync.
TOKEN_PATTERN = r"(?u)\b\w\w+\b"


def load(path: Path) -> tuple[list[str], list[str]]:
    texts, labels, seen = [], [], set()
    for line in path.read_text(encoding="latin-1").splitlines():
        if "@" not in line:
            continue
        text, label = line.rsplit("@", 1)
        text, label = text.strip(), label.strip()
        if label not in LABELS or not text:
            continue
        key = text.lower()
        if key in seen:  # drop exact duplicates so they can't leak across the split
            continue
        seen.add(key)
        texts.append(text)
        labels.append(label)
    return texts, labels


def main() -> None:
    if not DATA.exists():
        sys.exit(f"Missing {DATA}. Run: python ml/download_data.py")

    X, y = load(DATA)
    print(f"Loaded {len(X)} unique sentences")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    vec = dict(lowercase=True, token_pattern=TOKEN_PATTERN, sublinear_tf=True, min_df=2)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # 1) Baselines
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    nb = Pipeline([("tfidf", TfidfVectorizer(**vec, ngram_range=(1, 2))), ("clf", ComplementNB())])
    nb.fit(X_train, y_train)

    # 2) Main model, tuned with cross-validation on the training split only
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(**vec)),
        ("clf", LogisticRegression(max_iter=4000, class_weight="balanced")),
    ])
    grid = GridSearchCV(
        pipe,
        {"tfidf__ngram_range": [(1, 1), (1, 2)], "tfidf__max_features": [5000, 10000],
         "clf__C": [1, 3, 10]},
        scoring="f1_macro", cv=cv, n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    model = grid.best_estimator_
    print("Best params:", grid.best_params_, f"CV macro-F1 {grid.best_score_:.3f}")

    def score(m):
        p = m.predict(X_test)
        return {"accuracy": round(accuracy_score(y_test, p), 4),
                "macro_f1": round(f1_score(y_test, p, average="macro"), 4)}

    pred = model.predict(X_test)
    report = {
        "dataset": "Financial PhraseBank v1.0, Sentences_50Agree (Malo et al., 2014)",
        "n_train": len(X_train), "n_test": len(X_test),
        "class_counts": {l: int(sum(1 for v in y if v == l)) for l in LABELS},
        "best_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in grid.best_params_.items()},
        "cv_macro_f1": round(grid.best_score_, 4),
        "test": {
            "majority_baseline": score(baseline),
            "complement_naive_bayes": score(nb),
            "tfidf_logreg": score(model),
        },
        "per_class": classification_report(y_test, pred, labels=LABELS, output_dict=True),
        "confusion_matrix": {"labels": LABELS,
                             "matrix": confusion_matrix(y_test, pred, labels=LABELS).tolist()},
    }
    print(classification_report(y_test, pred, labels=LABELS, digits=3))
    OUT_REPORT.write_text(json.dumps(report, indent=2))

    # 3) Refit on all data for the shipped model, then export
    final = Pipeline([
        ("tfidf", TfidfVectorizer(**vec, ngram_range=grid.best_params_["tfidf__ngram_range"],
                                  max_features=grid.best_params_["tfidf__max_features"])),
        ("clf", LogisticRegression(max_iter=4000, class_weight="balanced",
                                   C=grid.best_params_["clf__C"])),
    ]).fit(X, y)
    tfidf, clf = final.named_steps["tfidf"], final.named_steps["clf"]
    order = [list(clf.classes_).index(l) for l in LABELS]
    vocab = tfidf.vocabulary_
    terms = sorted(vocab, key=vocab.get)
    coef = clf.coef_[order]
    export = {
        "version": 1,
        "labels": LABELS,
        "ngram_range": list(tfidf.ngram_range),
        "token_pattern": TOKEN_PATTERN,
        "sublinear_tf": True,
        "terms": terms,
        "idf": [round(float(v), 5) for v in tfidf.idf_],
        "coef": [[round(float(c), 5) for c in row] for row in coef],
        "intercept": [round(float(v), 5) for v in clf.intercept_[order]],
        "metrics": report["test"]["tfidf_logreg"],
        "baseline": report["test"]["majority_baseline"],
        "n_train": len(X),
    }
    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    OUT_MODEL.write_text(json.dumps(export, separators=(",", ":")))

    # Parity fixtures: the JS test checks the browser model gives the same answers
    probs = final.predict_proba(X_test[:200])[:, order]
    fixtures = [{"text": t, "probs": [round(float(p), 5) for p in row]}
                for t, row in zip(X_test[:200], probs)]
    (ROOT / "web" / "src" / "__fixtures__.json").write_text(json.dumps(fixtures))
    print(f"Wrote {OUT_MODEL} ({OUT_MODEL.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
