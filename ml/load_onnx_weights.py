"""Восстанавливает веса ruBert-base из ONNX-модели MedicalTime в PyTorch-модель MedicalBert.

Смещения, нормировки и эмбеддинги в ONNX хранятся под исходными именами PyTorch.
Матрицы линейных слоёв при экспорте получили служебные имена (val_*) и транспонированы:
их порядок восстанавливается по графу — для каждого слоя идут q, k, v, выход внимания,
вход и выход полносвязного блока. Правильность проверяется сравнением с onnxruntime.
"""
import sys

import numpy as np
import onnx
import torch
from onnx import numpy_helper

from model import Config, MedicalBert


def load(onnx_path: str) -> MedicalBert:
    m = onnx.load(onnx_path)  # подтягивает model.onnx.data из той же папки
    init = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}

    # матрицы MatMul с весом-инициализатором в порядке следования в графе
    mats = [init[n.input[1]] for n in m.graph.node
            if n.op_type == "MatMul" and n.input[1] in init and init[n.input[1]].ndim == 2]
    c = Config()
    expected = c.layers * 6
    if len(mats) < expected:
        raise RuntimeError(f"Найдено {len(mats)} матриц, ожидалось не меньше {expected}")

    model = MedicalBert(c)
    sd = model.state_dict()
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    sd["emb.word.weight"] = T(init["bert.embeddings.word_embeddings.weight"])
    sd["emb.pos.weight"] = T(init["bert.embeddings.position_embeddings.weight"])
    sd["emb.tok_type.weight"] = T(init["bert.embeddings.token_type_embeddings.weight"])
    sd["emb.norm.weight"] = T(init["bert.embeddings.LayerNorm.weight"])
    sd["emb.norm.bias"] = T(init["bert.embeddings.LayerNorm.bias"])

    names = [("q", "attention.self.query"), ("k", "attention.self.key"), ("v", "attention.self.value"),
             ("attn_out", "attention.output.dense"), ("ff_in", "intermediate.dense"), ("ff_out", "output.dense")]
    for i in range(c.layers):
        p = f"bert.encoder.layer.{i}."
        for j, (ours, theirs) in enumerate(names):
            sd[f"layers.{i}.{ours}.weight"] = T(mats[i * 6 + j].T)  # ONNX хранит W^T
            sd[f"layers.{i}.{ours}.bias"] = T(init[p + theirs + ".bias"])
        sd[f"layers.{i}.attn_norm.weight"] = T(init[p + "attention.output.LayerNorm.weight"])
        sd[f"layers.{i}.attn_norm.bias"] = T(init[p + "attention.output.LayerNorm.bias"])
        sd[f"layers.{i}.ff_norm.weight"] = T(init[p + "output.LayerNorm.weight"])
        sd[f"layers.{i}.ff_norm.bias"] = T(init[p + "output.LayerNorm.bias"])
    model.load_state_dict(sd)
    return model.eval()


def verify(onnx_path: str, model: MedicalBert, vocab: str):
    """Сравнивает скрытое состояние [CLS] → логиты исходной модели с нашим восстановлением."""
    import onnxruntime as ort
    from transformers import BertTokenizerFast

    m = onnx.load(onnx_path)
    init = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    tok = BertTokenizerFast(vocab, do_lower_case=False, strip_accents=False)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    pooler_w = torch.from_numpy(init["bert.pooler.dense.weight"])
    pooler_b = torch.from_numpy(init["bert.pooler.dense.bias"])
    cls_w = torch.from_numpy(init["classifier.weight"])
    cls_b = torch.from_numpy(init["classifier.bias"])
    worst = 0.0
    for text in ["Введение кеторолака 2 мл в/м", "Наложение шины на правую голень", "Обработка раны антисептиком"]:
        e = tok(text, return_tensors="np")
        feeds = {k: e[k].astype(np.int64) for k in ["input_ids", "attention_mask", "token_type_ids"]}
        ref = sess.run(["logits"], feeds)[0]
        with torch.no_grad():
            h = model.encode(torch.from_numpy(feeds["input_ids"]), torch.from_numpy(feeds["attention_mask"]))
            pooled = torch.tanh(h[:, 0] @ pooler_w.T + pooler_b)
            ours = (pooled @ cls_w.T + cls_b).numpy()
        worst = max(worst, float(np.abs(ref - ours).max()))
        print(f"{text!r}: ONNX={ref.round(4)} ours={ours.round(4)}")
    print("максимальное расхождение логитов:", worst)
    if worst > 1e-3:
        raise RuntimeError("Веса восстановлены неверно")


if __name__ == "__main__":
    path, vocab, out = sys.argv[1], sys.argv[2], sys.argv[3]
    model = load(path)
    verify(path, model, vocab)
    sd = {k: v for k, v in model.state_dict().items() if not k.startswith(("cls_head", "token_head"))}
    torch.save(sd, out)
    print("сохранено:", out)
