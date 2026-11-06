"""Дообучение ruBert-base на распознавание клинически значимых признаков в тексте карты вызова СМП.

Схема: эмбеддинги и нижние слои заморожены, их выход один раз вычисляется и кэшируется (CPU-обучение).
Обучаются верхние K слоёв и две головы: классификация текста (5 признаков) и разметка токенов-доказательств.
Функция потерь: BCE(классы) + λ·BCE(токены, только реальные токены).

Пример:  python3 train.py --top 4 --lr 3e-5 --epochs 3 --name top4_lr3e-5
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from transformers import BertTokenizerFast

from model import LABELS, MedicalBert

FROZEN_UNTIL = 8  # кэш строится после слоя 8; при --top K < 4 слои 8..12-K прогоняются без градиента
torch.set_num_threads(2)


def encode_split(tok, path, max_len=128):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    items = []
    for r in rows:
        e = tok(r["text"], truncation=True, max_length=max_len, return_offsets_mapping=True)
        tags = np.zeros((len(e["input_ids"]), len(LABELS)), dtype=np.float32)
        for s, t, lab in r["spans"]:
            j = LABELS.index(lab)
            for i, (a, b) in enumerate(e["offset_mapping"]):
                if b > a and a < t and b > s:
                    tags[i, j] = 1
        items.append({"ids": e["input_ids"], "y": np.array([r["labels"][k] for k in LABELS], np.float32), "tags": tags})
    return items


def batches(items, bs, shuffle):
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))  # группировка по длине
    chunks = [order[i:i + bs] for i in range(0, len(order), bs)]
    if shuffle:
        random.shuffle(chunks)
    for ch in chunks:
        n = max(len(items[i]["ids"]) for i in ch)
        ids = torch.zeros(len(ch), n, dtype=torch.long)
        mask = torch.zeros(len(ch), n, dtype=torch.long)
        tags = torch.zeros(len(ch), n, len(LABELS))
        for r, i in enumerate(ch):
            L = len(items[i]["ids"])
            ids[r, :L] = torch.tensor(items[i]["ids"]); mask[r, :L] = 1
            tags[r, :L] = torch.from_numpy(items[i]["tags"])
        y = torch.from_numpy(np.stack([items[i]["y"] for i in ch]))
        yield ch, ids, mask, y, tags


@torch.no_grad()
def build_cache(model, items, bs=32):
    """Выход слоя FROZEN_UNTIL для каждого примера (float16, без паддинга)."""
    model.eval()
    t0 = time.time()
    for ch, ids, mask, *_ in batches(items, bs, shuffle=False):
        h = model.encode(ids, mask, stop=FROZEN_UNTIL)
        for r, i in enumerate(ch):
            items[i]["h"] = h[r, :len(items[i]["ids"])].half()
    print(f"  кэш построен за {time.time() - t0:.0f} с")


def hidden_batch(items, ch, n):
    h = torch.zeros(len(ch), n, 768)
    for r, i in enumerate(ch):
        h[r, :items[i]["h"].shape[0]] = items[i]["h"].float()
    return h


def run(model, items, ch, ids, mask, top, train):
    h = hidden_batch(items, ch, ids.shape[1])
    first_trainable = 12 - top
    with torch.no_grad():
        h = model.encode(None, mask, start=FROZEN_UNTIL, stop=first_trainable, hidden=h)
    h = model.encode(None, mask, start=first_trainable, stop=12, hidden=h)
    return model.heads(h)


@torch.no_grad()
def evaluate(model, items, top, thr=0.5):
    model.eval()
    P, Y, tp, fp, fn = [], [], 0, 0, 0
    for ch, ids, mask, y, tags in batches(items, 64, shuffle=False):
        cls, tok = run(model, items, ch, ids, mask, top, False)
        P.append(torch.sigmoid(cls)); Y.append(y)
        pt = (torch.sigmoid(tok) > thr) & mask[..., None].bool()
        gt = tags.bool()
        tp += (pt & gt).sum().item(); fp += (pt & ~gt).sum().item(); fn += (~pt & gt).sum().item()
    P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
    pr, rc, f1, _ = precision_recall_fscore_support(Y, P > thr, average=None, zero_division=0)
    res = {lab: {"precision": round(float(pr[i]), 3), "recall": round(float(rc[i]), 3), "f1": round(float(f1[i]), 3)}
           for i, lab in enumerate(LABELS)}
    res["macro_f1"] = round(float(f1.mean()), 4)
    res["token_f1"] = round(2 * tp / max(1, 2 * tp + fp + fn), 4)
    return res, P, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=4, help="сколько верхних слоёв дообучать (0..4)")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lam", type=float, default=1.0, help="вес потерь токенной головы")
    ap.add_argument("--train_n", type=int, default=0, help="ограничить обучающую выборку (0 — вся)")
    ap.add_argument("--name", default="run")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--data", default="../data", help="папка с train/val/test.jsonl")
    ap.add_argument("--init", default="", help="продолжить обучение с чекпойнта (например, checkpoints/final.pt)")
    a = ap.parse_args()
    random.seed(0); torch.manual_seed(0)

    tok = BertTokenizerFast("base/vocab.txt", do_lower_case=False, strip_accents=False)
    # кэш выхода замороженных слоёв строится один раз для каждой папки данных
    cache_file = Path("cache/cache.pt") if Path(a.data).resolve() == Path("../data").resolve() \
        else Path(f"cache/cache_{Path(a.data).resolve().name}.pt")
    if cache_file.exists():
        splits = torch.load(cache_file, weights_only=False)
    else:
        model = MedicalBert(); model.load_state_dict(torch.load("base/rubert_base.pt"), strict=False)
        splits = {s: encode_split(tok, f"{a.data}/{s}.jsonl") for s in ["train", "val", "test"]}
        for s, it in splits.items():
            print("кэш:", s); build_cache(model, it)
        cache_file.parent.mkdir(exist_ok=True); torch.save(splits, cache_file)
    train, val, test = splits["train"], splits["val"], splits["test"]
    if a.train_n:
        train = random.Random(1).sample(train, a.train_n)

    model = MedicalBert(); model.load_state_dict(torch.load("base/rubert_base.pt"), strict=False)
    if a.init:
        model.load_state_dict(torch.load(a.init), strict=False)
    for p in model.parameters():
        p.requires_grad = False
    trainable = [p for l in model.layers[12 - a.top:] for p in l.parameters()] if a.top else []
    heads = list(model.cls_head.parameters()) + list(model.token_head.parameters())
    for p in trainable + heads:
        p.requires_grad = True
    groups = [{"params": heads, "lr": a.head_lr}] + ([{"params": trainable, "lr": a.lr}] if trainable else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = a.epochs * ((len(train) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=steps, pct_start=0.1)
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")

    log = {"args": vars(a), "epochs": []}
    best, t0 = -1, time.time()
    for ep in range(a.epochs):
        model.train()
        losses = []
        for ch, ids, mask, y, tags in batches(train, a.bs, shuffle=True):
            cls, tokl = run(model, train, ch, ids, mask, a.top, True)
            m = mask[..., None].float()
            loss = bce(cls, y).mean() + a.lam * (bce(tokl, tags) * m).sum() / (m.sum() * len(LABELS))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            losses.append(loss.item())
        res, *_ = evaluate(model, val, a.top)
        rec = {"epoch": ep + 1, "loss": round(float(np.mean(losses)), 4), "val": res, "elapsed_s": round(time.time() - t0)}
        log["epochs"].append(rec)
        print(f"[{a.name}] эпоха {ep + 1}: loss={rec['loss']:.4f} val macro-F1={res['macro_f1']:.4f} "
              f"token-F1={res['token_f1']:.4f} ({rec['elapsed_s']} с)", flush=True)
        if res["macro_f1"] > best:
            best = res["macro_f1"]
            best_state = {k: v.clone() for k, v in model.state_dict().items() if v.requires_grad or "head" in k or "layers" in k}

    model.load_state_dict(best_state, strict=False)
    test_res, P, Y = evaluate(model, test, a.top)
    log["best_val_macro_f1"], log["test"] = best, test_res
    print(f"[{a.name}] TEST macro-F1={test_res['macro_f1']:.4f} token-F1={test_res['token_f1']:.4f} :: "
          + "  ".join(f"{l}={test_res[l]['f1']:.2f}" for l in LABELS), flush=True)
    Path("results").mkdir(exist_ok=True)
    json.dump(log, open(f"results/{a.name}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if a.save:
        Path("checkpoints").mkdir(exist_ok=True)
        torch.save(model.state_dict(), f"checkpoints/{a.name}.pt")
        np.save(f"results/{a.name}_test_probs.npy", P)


if __name__ == "__main__":
    main()
