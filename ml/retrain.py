"""Дообучение модели на датасете, размеченном в АРМ разметки, и подготовка новой модели для сервера.

    python3 retrain.py --markup dataset_20261220.jsonl

Шаги:
  1. Размеченные карты делятся на обучающую и проверочную части (по хэшу id — разбиение воспроизводимо).
  2. К ним добавляется исходный обучающий набор (../data), чтобы модель не «забыла» то, чему уже научилась;
     размеченные карты повторяются --oversample раз — они ближе к реальным картам и важнее.
  3. Обучение тем же способом, что и итоговая модель (train.py: верхние 4 слоя, lr 1e-4),
     по умолчанию — продолжение с текущей модели (checkpoints/final.pt).
  4. Экспорт в ONNX INT8 в папку --out и model_info.json со сведениями об обучении.
     Папку целиком копируют в папку модели на сервере (deploy/update-model.sh).
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from model import LABELS


def read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def check_row(r, n):
    assert isinstance(r.get("text"), str) and r["text"], f"строка {n}: нет текста"
    assert all(k in r.get("labels", {}) for k in LABELS), f"строка {n}: не все признаки"
    for s, e, lab in r.get("spans", []):
        assert 0 <= s < e <= len(r["text"]) and lab in LABELS, f"строка {n}: неверный фрагмент {s}-{e} {lab}"


def bucket(card_id, val_frac):
    h = int(hashlib.sha256(card_id.encode("utf-8")).hexdigest()[:8], 16)
    return "val" if h % 1000 < val_frac * 1000 else "train"


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"text": r["text"], "labels": r["labels"], "spans": r.get("spans", [])}, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markup", required=True, help="датасет из АРМ разметки (.jsonl)")
    ap.add_argument("--base-data", default="../data", help="исходный набор (train/val/test.jsonl); пусто — не добавлять")
    ap.add_argument("--oversample", type=int, default=5, help="сколько раз повторить размеченные карты в обучении")
    ap.add_argument("--val-frac", type=float, default=0.2, help="доля размеченных карт для проверки")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--init", default="checkpoints/final.pt", help="с какой модели продолжать; пусто — с базовой ruBert")
    ap.add_argument("--out", default="export_retrain", help="куда положить новую модель")
    ap.add_argument("--work", default="../data_retrain", help="рабочая папка с собранным набором")
    a = ap.parse_args()

    markup = read(a.markup)
    for n, r in enumerate(markup, 1):
        check_row(r, n)
    if not markup:
        sys.exit("В датасете нет размеченных карт")
    parts = {"train": [], "val": []}
    for r in markup:
        parts[bucket(r.get("id", r["text"]), a.val_frac)].append(r)
    print(f"Размеченных карт: {len(markup)} (обучение {len(parts['train'])}, проверка {len(parts['val'])})")

    base = {s: (read(Path(a.base_data) / f"{s}.jsonl") if a.base_data else []) for s in ["train", "val", "test"]}
    train = base["train"] + parts["train"] * a.oversample
    val = base["val"] + parts["val"]
    test = base["test"] + parts["val"]   # проверка на размеченных картах входит и в итоговый тест
    if not val:
        val = parts["train"]
    if not test:
        test = val

    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    write(work / "train.jsonl", train); write(work / "val.jsonl", val); write(work / "test.jsonl", test)
    write(work / "markup_val.jsonl", parts["val"])
    print(f"Набор для обучения: train {len(train)}, val {len(val)}, test {len(test)} → {work}")

    cache = Path(f"cache/cache_{work.resolve().name}.pt")
    if cache.exists():
        cache.unlink()   # набор изменился — кэш замороженных слоёв строится заново
    cmd = [sys.executable, "train.py", "--top", "4", "--lr", "1e-4", "--epochs", str(a.epochs),
           "--data", str(work), "--name", "retrain", "--save"] + (["--init", a.init] if a.init else [])
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    subprocess.run([sys.executable, "export_onnx.py", "checkpoints/retrain.pt", a.out, str(work)], check=True)

    result = json.load(open("results/retrain.json", encoding="utf-8"))
    info = {
        "trainedAt": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "markupFile": Path(a.markup).name,
        "markupExamples": len(markup),
        "trainExamples": len(train),
        "startedFrom": a.init or "ruBert-base",
        "epochs": a.epochs,
        "test": result["test"],
        "onnx": json.load(open(Path(a.out) / "export_report.json", encoding="utf-8")).get("model.onnx"),
    }
    json.dump(info, open(Path(a.out) / "model_info.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for junk in ["model_fp32.onnx", "test_probs_model.npy", "test_probs_model_fp32.npy"]:
        (Path(a.out) / junk).unlink(missing_ok=True)   # на сервер нужны только model.onnx, vocab.txt, labels.json
    print(f"Готово: {a.out}/model.onnx, macro-F1 на тесте {result['test']['macro_f1']}")


if __name__ == "__main__":
    main()
