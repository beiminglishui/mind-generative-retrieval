from collections import defaultdict
from itertools import islice

BASE = ("pop", "category", "bm25", "nrms")
FIVE = BASE + ("ann",)
SIX = FIVE + ("g",)


def rrf(channels: dict, weights: dict, active, k=300, constant=60, depth=None) -> dict:
    scores = defaultdict(float)
    for name, weight in weights.items():
        if weight < 0:
            raise ValueError("negative weight")
        if weight == 0:
            continue
        unique = dict.fromkeys(i for i in channels[name] if i in active)
        for rank, i in enumerate(islice(unique, depth), 1):
            scores[i] += weight / (constant + rank)
    return dict(sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k])


def fuse(channels, active, c, names=SIX, wide=False):
    return rrf(
        channels,
        {n: c["weights"][n] for n in names},
        active,
        depth=c["wide"] if wide else c["depth"],
    )
