"""Экспорт дообученной модели в ONNX, квантизация INT8 и сравнение качества/скорости.

python3 export_onnx.py checkpoints/<name>.pt out_dir [папка_данных]
В out_dir: model.onnx (INT8, используется сервисом), model_fp32.onnx, vocab.txt, labels.json, export_report.json,
а также tokenizer_reference.jsonl — эталонная токенизация для проверки C#-токенизатора.
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import precision_recall_fscore_support
from transformers import BertTokenizerFast

from model import LABELS, MedicalBert


def export(ckpt: str, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    model = MedicalBert()
    model.load_state_dict(torch.load("base/rubert_base.pt"), strict=False)
    model.load_state_dict(torch.load(ckpt), strict=False)
    model.eval()
    ids = torch.tensor([[2, 1000, 2000, 3]])
    fp32 = out / "model_fp32.onnx"
    torch.onnx.export(model, (ids, torch.ones_like(ids), torch.zeros_like(ids)), str(fp32),
                      input_names=["input_ids", "attention_mask", "token_type_ids"],
                      output_names=["features", "token_probs"],
                      dynamic_axes={n: {0: "batch", 1: "seq"} for n in ["input_ids", "attention_mask", "token_type_ids", "token_probs"]}
                                   | {"features": {0: "batch"}},
                      opset_version=17, dynamo=False)
    quantize_dynamic(str(fp32), str(out / "model.onnx"), weight_type=QuantType.QInt8)
    shutil.copy("base/vocab.txt", out / "vocab.txt")
    json.dump(LABELS, open(out / "labels.json", "w"), ensure_ascii=False)
    return model


def evaluate(path: Path, tok, rows):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    P, Y, times = [], [], []
    for r in rows:
        e = tok(r["text"], return_tensors="np", truncation=True, max_length=128)
        feeds = {k: e[k].astype(np.int64) for k in ["input_ids", "attention_mask", "token_type_ids"]}
        t = time.perf_counter()
        feat, _ = sess.run(None, feeds)
        times.append(time.perf_counter() - t)
        P.append(feat[0]); Y.append([r["labels"][k] for k in LABELS])
    P, Y = np.array(P), np.array(Y)
    pr, rc, f1, _ = precision_recall_fscore_support(Y, P > 0.5, average=None, zero_division=0)
    return {"macro_f1": round(float(f1.mean()), 4),
            "per_label_f1": {l: round(float(f1[i]), 3) for i, l in enumerate(LABELS)},
            "latency_ms_mean": round(1000 * float(np.mean(times)), 1),
            "latency_ms_p95": round(1000 * float(np.percentile(times, 95)), 1),
            "size_mb": round(path.stat().st_size / 2**20, 1)}, P


if __name__ == "__main__":
    ckpt, out = sys.argv[1], Path(sys.argv[2])
    data = sys.argv[3] if len(sys.argv) > 3 else "../data"
    model = export(ckpt, out)
    tok = BertTokenizerFast("base/vocab.txt", do_lower_case=False, strip_accents=False)
    rows = [json.loads(l) for l in open(f"{data}/test.jsonl", encoding="utf-8")]

    # сверка ONNX с PyTorch на одном примере
    e = tok(rows[0]["text"], return_tensors="pt")
    with torch.no_grad():
        ref = model(e["input_ids"], e["attention_mask"], e["token_type_ids"])[0].numpy()
    got = ort.InferenceSession(str(out / "model_fp32.onnx")).run(None, {k: e[k].numpy() for k in ["input_ids", "attention_mask", "token_type_ids"]})[0]
    print("расхождение PyTorch/ONNX:", float(np.abs(ref - got).max()))

    report = {}
    for name in ["model_fp32.onnx", "model.onnx"]:
        report[name], P = evaluate(out / name, tok, rows)
        print(name, report[name])
        np.save(out / f"test_probs_{name.split('.')[0]}.npy", P)
    json.dump(report, open(out / "export_report.json", "w"), ensure_ascii=False, indent=1)

    with open(out / "tokenizer_reference.jsonl", "w", encoding="utf-8") as f:
        for r in rows[:300]:
            enc = tok(r["text"], return_offsets_mapping=True)
            f.write(json.dumps({"text": r["text"], "ids": enc["input_ids"], "offsets": enc["offset_mapping"]}, ensure_ascii=False) + "\n")
