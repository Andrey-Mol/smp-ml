"""Компактная реализация BERT (архитектура ruBert-base) с двумя «головами»:
  * cls_head   — многометочная классификация всего текста (5 признаков, сигмоида);
  * token_head — для каждого токена вероятность того, что он входит во фрагмент-доказательство
                 соответствующего признака (используется для подсветки текста в интерфейсе).
Собственная реализация (а не transformers.BertModel) позволяет напрямую загрузить веса из ONNX,
заморозить нижние слои и кэшировать их выходы, а затем экспортировать модель обратно в ONNX.
"""
import math

import torch
from torch import nn

LABELS = ["pain", "oncology", "vaccine", "seizures", "vomiting"]


class Config:
    vocab_size = 120138
    hidden = 768
    layers = 12
    heads = 12
    intermediate = 3072
    max_pos = 512
    type_vocab = 2
    eps = 1e-12


class Embeddings(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.word = nn.Embedding(c.vocab_size, c.hidden)
        self.pos = nn.Embedding(c.max_pos, c.hidden)
        self.tok_type = nn.Embedding(c.type_vocab, c.hidden)
        self.norm = nn.LayerNorm(c.hidden, eps=c.eps)

    def forward(self, ids, types):
        positions = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        return self.norm(self.word(ids) + self.pos(positions) + self.tok_type(types))


class Layer(nn.Module):
    """Один слой трансформера: многоголовое самовнимание + полносвязный блок, Post-LN как в BERT."""

    def __init__(self, c: Config):
        super().__init__()
        self.h, self.d = c.heads, c.hidden // c.heads
        self.q, self.k, self.v = (nn.Linear(c.hidden, c.hidden) for _ in range(3))
        self.attn_out = nn.Linear(c.hidden, c.hidden)
        self.attn_norm = nn.LayerNorm(c.hidden, eps=c.eps)
        self.ff_in = nn.Linear(c.hidden, c.intermediate)
        self.ff_out = nn.Linear(c.intermediate, c.hidden)
        self.ff_norm = nn.LayerNorm(c.hidden, eps=c.eps)
        self.drop = nn.Dropout(0.1)

    def forward(self, x, add_mask):
        b, n, _ = x.shape
        split = lambda t: t.view(b, n, self.h, self.d).transpose(1, 2)
        q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.d) + add_mask
        ctx = (self.drop(scores.softmax(-1)) @ v).transpose(1, 2).reshape(b, n, -1)
        x = self.attn_norm(x + self.drop(self.attn_out(ctx)))
        return self.ff_norm(x + self.drop(self.ff_out(nn.functional.gelu(self.ff_in(x)))))


class MedicalBert(nn.Module):
    def __init__(self, c: Config = Config(), n_labels: int = len(LABELS)):
        super().__init__()
        self.emb = Embeddings(c)
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.layers))
        self.drop = nn.Dropout(0.1)
        self.cls_head = nn.Linear(c.hidden, n_labels)
        self.token_head = nn.Linear(c.hidden, n_labels)

    @staticmethod
    def additive_mask(mask):
        return (1.0 - mask[:, None, None, :].float()) * -1e4

    def encode(self, ids, mask, types=None, start=0, stop=None, hidden=None):
        """Прогоняет слои [start, stop). Если hidden не задан — начинает с эмбеддингов."""
        if hidden is None:
            hidden = self.emb(ids, torch.zeros_like(ids) if types is None else types)
        add = self.additive_mask(mask)
        for layer in self.layers[start:stop]:
            hidden = layer(hidden, add)
        return hidden

    def heads(self, hidden):
        h = self.drop(hidden)
        return self.cls_head(h[:, 0]), self.token_head(h)

    def forward(self, input_ids, attention_mask, token_type_ids):
        """Полный проход для экспорта: вероятности признаков [B,5] и вероятности токенов [B,L,5]."""
        cls_logits, tok_logits = self.heads(self.encode(input_ids, attention_mask, token_type_ids))
        return torch.sigmoid(cls_logits), torch.sigmoid(tok_logits)
