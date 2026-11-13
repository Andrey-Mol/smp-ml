"""Базовые решения для сравнения с ruBERT:
1) «Ключевые слова» — регулярные выражения без учёта отрицаний (так работают жёсткие алгоритмические проверки);
2) TF-IDF по символьным n-граммам + логистическая регрессия (классическое машинное обучение).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support

LABELS = ["pain", "oncology", "vaccine", "seizures", "vomiting"]
KEYWORDS = {
    "pain": r"бол|б-ли|ноет",
    "oncology": r"\bрак|онко|\bзно\b|\bcr\b|меланом|лимфом|лейкоз|метастаз",
    "vaccine": r"привит|прививк|прививоч|вакцин|медотвод",
    "seizures": r"судорог|судорож|эпиприступ",
    "vomiting": r"рвот|рвал|рвало",
}


def load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return [r["text"] for r in rows], np.array([[r["labels"][k] for k in LABELS] for r in rows])


def report(name, y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average=None, zero_division=0)
    res = {lab: {"precision": round(float(pr[i]), 3), "recall": round(float(rc[i]), 3), "f1": round(float(f1[i]), 3)}
           for i, lab in enumerate(LABELS)}
    res["macro_f1"] = round(float(f1.mean()), 3)
    print(f"{name:28s} macro-F1={res['macro_f1']:.3f}  " + "  ".join(f"{l}={res[l]['f1']:.2f}" for l in LABELS))
    return res


if __name__ == "__main__":
    data = Path(sys.argv[1] if len(sys.argv) > 1 else "../data")
    Xtr, ytr = load(data / "train.jsonl")
    Xva, yva = load(data / "val.jsonl")
    Xte, yte = load(data / "test.jsonl")
    results = {}

    kw = lambda X: np.array([[int(bool(re.search(KEYWORDS[l], t.lower()))) for l in LABELS] for t in X])
    results["keywords_val"] = report("Ключевые слова / val", yva, kw(Xva))
    results["keywords_test"] = report("Ключевые слова / test", yte, kw(Xte))

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, lowercase=True)
    Ttr, Tva, Tte = vec.fit_transform(Xtr), vec.transform(Xva), vec.transform(Xte)
    best_c, best = None, -1
    for c in [0.3, 1, 3, 10, 30]:
        p = np.column_stack([LogisticRegression(C=c, max_iter=2000).fit(Ttr, ytr[:, i]).predict(Tva) for i in range(len(LABELS))])
        f = precision_recall_fscore_support(yva, p, average="macro", zero_division=0)[2]
        print(f"  TF-IDF C={c}: val macro-F1={f:.3f}")
        if f > best:
            best, best_c = f, c
    models = [LogisticRegression(C=best_c, max_iter=2000).fit(Ttr, ytr[:, i]) for i in range(len(LABELS))]
    pred = lambda T: np.column_stack([m.predict(T) for m in models])
    results["tfidf_C"] = best_c
    results["tfidf_val"] = report(f"TF-IDF+LogReg (C={best_c}) / val", yva, pred(Tva))
    results["tfidf_test"] = report(f"TF-IDF+LogReg (C={best_c}) / test", yte, pred(Tte))

    Path("results").mkdir(exist_ok=True)
    json.dump(results, open("results/baseline.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
