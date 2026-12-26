"""Title and user multi-head self attention with additive pooling."""

from collections import Counter

import torch
from torch import nn

from .encoding import terms
from .utils import batches


class AttentionPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.attention = nn.MultiheadAttention(d, 4, batch_first=True)
        self.pool = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1, bias=False))

    def forward(self, x, valid):
        # One finite key avoids NaNs for entirely padded histories.
        safe = valid.clone()
        safe[:, 0] = True
        h = self.attention(x, x, x, key_padding_mask=~safe, need_weights=False)[0]
        w = self.pool(h).squeeze(-1).masked_fill(~safe, -torch.inf).softmax(-1)
        return (h * (w * valid).unsqueeze(-1)).sum(1)


class NRMS(nn.Module):
    def __init__(self, articles: dict, fit: set, d: int):
        super().__init__()
        freq = Counter(t for i in sorted(fit) for t in terms(articles[i].title))
        self.lex = {w: j + 2 for j, (w, _) in enumerate(freq.most_common(60000))}
        self.word = nn.Embedding(len(self.lex) + 2, d, padding_idx=0)
        self.news = AttentionPool(d)
        self.user = AttentionPool(d)
        self.titles = {}
        self.add(articles)

    def add(self, articles):
        for i, a in articles.items():
            row = [self.lex.get(w, 1) for w in terms(a.title)[:30]] or [1]
            self.titles[i] = row + [0] * (30 - len(row))

    def encode(self, ids):
        x = torch.tensor([self.titles[i] for i in ids], device=self.word.weight.device)
        return self.news(self.word(x), x.ne(0))

    def loss(self, rows):
        rows = [
            q
            for q in rows
            if q.clicks
            and q.clicks <= self.titles.keys()
            and any(i in self.titles and i not in q.clicks for i in q.shown)
        ]
        if not rows:
            return None
        ids = sorted({i for q in rows for i in q.history + q.shown if i in self.titles})
        lookup = {i: j + 1 for j, i in enumerate(ids)}
        z = self.encode(ids)
        z = torch.cat((z.new_zeros(1, z.shape[1]), z))

        def padded(groups):
            return nn.utils.rnn.pad_sequence(
                [torch.tensor([lookup.get(i, 0) for i in g] or [0]) for g in groups],
                batch_first=True,
            ).to(z.device)

        h = padded(q.history for q in rows)
        c = padded(q.shown for q in rows)
        u = self.user(z[h], h.ne(0))
        scores = (u[:, None] * z[c]).sum(-1).float().masked_fill(c.eq(0), -1e9)
        y = torch.zeros_like(scores)
        for j, q in enumerate(rows):
            for k, i in enumerate(q.shown):
                if i in q.clicks:
                    y[j, k] = 1 / len(q.clicks)
        return -(scores.log_softmax(-1) * y).sum(1).mean()

    @torch.inference_mode()
    def vectors(self, ids, batch):
        result = {}
        for keys in batches(sorted(ids), batch):
            result.update(zip(keys, self.encode(keys).cpu().numpy()))
        return result

    @torch.inference_mode()
    def users(self, histories, vectors):
        d = self.word.embedding_dim
        data = torch.zeros(len(histories), max(1, max(map(len, histories))), d)
        mask = torch.zeros(data.shape[:2], dtype=torch.bool)
        for j, h in enumerate(histories):
            for k, i in enumerate(h):
                if i in vectors:
                    data[j, k] = torch.from_numpy(vectors[i])
                    mask[j, k] = True
        return (
            self.user(data.to(self.word.weight.device), mask.to(self.word.weight.device))
            .cpu()
            .numpy()
        )
