import hashlib
import itertools
import random
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Residual(nn.Module):
    def __init__(self, width: int, sizes: list[int]):
        super().__init__()
        self.books = nn.ModuleList(nn.Embedding(k, width) for k in sizes)
        for b in self.books:
            nn.init.normal_(b.weight, std=0.05)

    @staticmethod
    def nearest(r, w):
        return (w.square().sum(1) - 2 * r @ w.T).argmin(1)

    @torch.no_grad()
    def initialize(self, z, steps=5):
        """Sequential residual k-means on fit data only."""
        for book in self.books:
            w = book.weight
            w.copy_(z[torch.randint(len(z), (len(w),), device=z.device)])
            for _ in range(steps):
                ids = self.nearest(z, w)
                counts = torch.bincount(ids, minlength=len(w))[:, None]
                sums = torch.zeros_like(w).index_add_(0, ids, z)
                w.copy_(torch.where(counts > 0, sums / counts.clamp_min(1), w))
            z = z - book(self.nearest(z, w))

    def forward(self, z):
        r = z
        codes = []
        cb = cm = 0.0
        for book in self.books:
            ids = self.nearest(r, book.weight)
            codes.append(ids)
            word = book(ids)
            cb = cb + F.mse_loss(word, r.detach())
            cm = cm + F.mse_loss(r, word.detach())
            r = r - word.detach()
        return z - r.detach(), torch.stack(codes, dim=1), cb, cm


class RQVAE(nn.Module):
    def __init__(self, dim: int, width: int, sizes: list[int], update="gradient"):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(dim, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )
        self.decoder = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, dim)
        )
        self.rq = Residual(width, sizes)
        if update not in ("gradient", "fixed"):
            raise ValueError(update)
        self.rq.requires_grad_(update == "gradient")

    def forward(self, x):
        q, codes, cb, cm = self.rq(self.encoder(x))
        return codes, dict(
            reconstruction=F.mse_loss(self.decoder(q), x), codebook=cb, commitment=cm
        )

    @torch.no_grad()
    def quantize(self, x):
        return self.rq(self.encoder(x))[1]


class Vocabulary:
    """0 start/pad, 1 separator, 2 empty, 3 unknown."""

    def __init__(self, sizes):
        if len(sizes) != 3 or min(sizes) < 1:
            raise ValueError(sizes)
        self.size = 4 + sum(sizes)
        self.levels = [range(4 + sum(sizes[:j]), 4 + sum(sizes[: j + 1])) for j in range(3)]
        self.paths = list(itertools.product(*self.levels))
        self.index = {p: j for j, p in enumerate(self.paths)}

    def tokens(self, codes) -> tuple:
        if min(codes) < 0:
            raise ValueError(codes)
        return tuple(level[c] for level, c in zip(self.levels, codes, strict=True))

    def decode(self, path) -> tuple:
        return tuple(level.index(c) for level, c in zip(self.levels, path, strict=True))


def assignment(semantic: dict, fit: set, vocab: Vocabulary, mode: str, seed: int) -> dict:
    """Permute entire paths or shuffle fit memberships. New IDs sample a fixed D0 prior."""
    rng = random.Random(seed)
    if mode == "semantic":
        return semantic
    if mode == "permutation":
        keys = sorted({semantic[i] for i in fit})
        # Two disjoint permutations preserve train-seen status.
        mapping = {}
        for group in (keys, sorted(set(vocab.paths) - set(keys))):
            values = group.copy()
            rng.shuffle(values)
            mapping.update(zip(group, values))
        return {i: mapping[p] for i, p in semantic.items()}
    if mode != "random":
        raise ValueError(mode)
    keys = sorted(fit)
    values = [semantic[i] for i in keys]
    rng.shuffle(values)
    out = dict(zip(keys, values))
    for i in sorted(semantic.keys() - fit):
        h = int.from_bytes(hashlib.blake2b(f"{seed}/{i}".encode(), digest_size=8).digest(), "big")
        out[i] = values[h % len(values)]
    return out


def diagnostics(
    paths: dict, vectors: dict, vocab: Vocabulary, fit: set, active: set, seed: int, seen=None
) -> dict:
    from .utils import ratio

    rng = random.Random(seed)
    counts = Counter(paths[i] for i in active)
    sizes = list(counts.values())
    levels = []
    for j, level in enumerate(vocab.levels):
        f = Counter(paths[i][j] for i in active)
        probs = np.array(list(f.values())) / max(len(active), 1)
        levels.append(
            dict(
                frequencies=[f[c] for c in level],
                usage=len(f) / len(level),
                entropy_bits=float(-sum(probs * np.log2(probs))),
            )
        )
    sums = {}
    for i in sorted(active):
        p = paths[i]
        sums[p] = sums.get(p, 0) + vectors[i].astype("float64")
    pairs = sum(n * (n - 1) for n in sizes)
    ids = sorted(active)
    train = {paths[i] for i in fit}
    new = active - (fit if seen is None else seen)
    return dict(
        levels=levels,
        prefix_load=[dict(Counter(str(paths[i][:j]) for i in active)) for j in (1, 2)],
        active_paths=len(counts),
        empty_fraction=1 - len(counts) / len(vocab.paths),
        mean=ratio(len(active), len(sizes)),
        median_p95_max=np.percentile(sizes, [50, 95, 100]).tolist() if sizes else [],
        largest_share=ratio(max(sizes, default=0), len(active)),
        within_cosine=ratio(sum(v @ v - counts[k] for k, v in sums.items()), pairs),
        random_cosine=float(
            np.mean(
                [
                    vectors[a] @ vectors[b]
                    for a, b in (rng.sample(ids, 2) for _ in range(min(5000, len(ids) * 5)))
                ]
            )
        )
        if len(ids) > 1
        else None,
        unseen_on_seen=ratio(sum(paths[i] in train for i in new), len(new)),
    )
