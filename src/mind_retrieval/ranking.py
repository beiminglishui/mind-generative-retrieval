"""Two LambdaRank stages. Only logged labels enter grouped training."""

import lightgbm as lgb
import numpy as np

from .fusion import FIVE
from .retrieval import signals


def features(ids, channels, detail, u, pool, c, extra=False):
    ranks = [{i: j for j, i in enumerate(channels[n], 1) if j <= c["depth"]} for n in FIVE]
    result = []
    for i in ids:
        row = [v for r in ranks for v in (int(i in r), 1 / r[i] if i in r else 0.0)]
        row.extend(signals(u, i, pool, c))
        if extra:
            row.extend([int(i in detail), *detail.get(i, (0, 0, 0))])
        result.append(row)
    return np.asarray(result, dtype=np.float32)


class Samples:
    """Persist exposed candidate features, plus request groups, for bounded ingestion."""

    def __init__(self, folder, name, extra):
        self.path = folder / (name + ".f32")
        self.file = self.path.open("wb")
        self.extra = extra
        self.groups = []
        self.width = 19 if extra else 15
        self.labels = self.path.with_suffix(".labels")
        self.target = self.labels.open("wb")

    def collect(self, q, candidates, channels, detail, u, pool, c):
        shown = set(q.shown)
        ids = [i for i in candidates if i in shown]
        y = [int(i in q.clicks) for i in ids]
        if not 0 < sum(y) < len(y):
            return
        x = features(ids, channels, detail, u, pool, c, self.extra)
        x.tofile(self.file)
        np.asarray(y, dtype=np.float32).tofile(self.target)
        self.groups.append(len(ids))

    def train(self, c):
        self.file.close()
        self.target.close()
        if not self.groups:
            raise ValueError("no D1 labeled groups with both classes")
        data = np.memmap(self.path, mode="r", dtype="float32").reshape(-1, self.width)
        params = dict(
            objective="lambdarank",
            metric="ndcg",
            learning_rate=0.08,
            num_leaves=15,
            min_data_in_leaf=c["min_leaf"],
            num_threads=c["threads"],
            verbosity=-1,
            seed=c["seed"],
            deterministic=True,
            force_col_wise=True,
        )
        # Both train on complete logged groups. Different truncation levels.
        models = []
        for k in (50, 10):
            ds = lgb.Dataset(
                data, label=np.memmap(self.labels, mode="r", dtype="float32"), group=self.groups
            )
            model = lgb.train(
                dict(params, lambdarank_truncation_level=k + 3), ds, num_boost_round=c["rounds"]
            )
            model.save_model(str(self.path.with_suffix(f".{k}.txt")))
            models.append(model)
        return models


def rank(candidates, models, channels, detail, u, pool, c, extra=False):
    ids = list(candidates)
    if not ids:
        return {300: [], 50: [], 10: []}
    x = features(ids, channels, detail, u, pool, c, extra)
    order = np.arange(len(ids))
    out = {300: ids}
    for k, model in zip((50, 10), models, strict=True):
        scores = model.predict(x[order], num_threads=c["threads"])
        order = order[np.argsort(-scores, kind="stable")[:k]]
        out[k] = [ids[j] for j in order]
    return out
