"""Target-level paired attribution. All hit counts stay integral until reporting."""

from collections import Counter, defaultdict
from math import isclose, log2

import numpy as np

from .utils import ratio

FACTORS = ["random_flat", "random_ar", "semantic_flat", "semantic_ar"]
STAGES = ("miss", "beam", "selected", "fused", "top50", "top10")


def effects(a, b, c, d):
    return dict(
        semantic=((c - a) + (d - b)) / 2,
        autoregression=((b - a) + (d - c)) / 2,
        interaction=(d - c) - (b - a),
        ar_random=b - a,
        ar_semantic=d - c,
        semantic_flat=c - a,
        semantic_ar=d - b,
    )


def dcg(ranked, y, k):
    return sum(1 / log2(j + 2) for j, i in enumerate(ranked[:k]) if i in y)


def ndcg(ranked, y, k):
    return ratio(dcg(ranked, y, k), sum(1 / log2(j + 2) for j in range(min(len(y), k))))


def official(scores: dict, y: set) -> dict:
    """MIND MRR averages reciprocal ranks over all positive items."""
    ordered = sorted(scores, key=lambda i: (-scores[i], i))
    neg = scores.keys() - y
    return dict(
        auc=ratio(
            sum((scores[i] > scores[j]) + 0.5 * (scores[i] == scores[j]) for i in y for j in neg),
            len(y) * len(neg),
        ),
        mrr=ratio(sum(1 / j for j, i in enumerate(ordered, 1) if i in y), len(y)),
        ndcg5=ndcg(ordered, y, 5),
        ndcg10=ndcg(ordered, y, 10),
    )


def decompose(t: set, p: dict, f: dict, k: int) -> tuple:
    a = t.intersection(p[300])
    b = t.intersection(f[300])
    x = t.intersection(p[k])
    y = t.intersection(f[k])
    assert x <= a and y <= b
    survived = len((b - a) & y)
    removed = len((a - b) & x)
    common = len(a & b & y) - len(a & b & x)
    assert survived - removed + common == len(y) - len(x)
    return survived, removed, common


def funnel(t, p, f, beam_items, g):
    remaining = t.difference(p[300])
    out = [remaining]
    for stage in (beam_items, g, f[300], f[50], f[10]):
        remaining = remaining.intersection(stage)
        out.append(remaining)
    return out


def routing(hist: Counter, rate: float):
    if not 0 <= rate <= 1:
        raise ValueError(rate)
    left = int(rate * sum(hist.values()))
    total = 0
    for delta, n in sorted(hist.items(), reverse=True):
        total += min(n, left) * delta
        left -= min(n, left)
    return total


def bootstrap(users: dict, rounds: int, seed: int) -> dict:
    """Resample user sufficient statistics jointly, using ratio of sums per draw."""
    if not users or not rounds:
        return {}
    names = sorted({name for row in users.values() for name in row})
    matrix = np.empty((len(users), len(names)), dtype=np.int64)
    for j, row in enumerate(users.values()):
        matrix[j] = [row.get(n, 0) for n in names]
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    for _ in range(rounds):
        weights = np.bincount(rng.integers(len(matrix), size=len(matrix)), minlength=len(matrix))
        r = Counter(dict(zip(names, weights @ matrix)))
        for tag in ("all", "seen", "unseen"):
            if r[tag]:
                draws[tag].append(r[tag + "_delta"] / r[tag])
        if not r["all"]:
            continue
        if set(FACTORS) <= r.keys():
            for n, v in effects(*(r[x] / r["all"] for x in FACTORS)).items():
                draws[n].append(v)
        beams = [n for n in names if n.startswith("beam_")]
        for j, n in enumerate(beams):
            for m in beams[j + 1 :]:
                draws[n + "-" + m].append((r[n] - r[m]) / r["all"])
    return {
        k: dict(valid=len(v), ci95=np.percentile(v, [2.5, 97.5]).tolist()) for k, v in draws.items()
    }


class Evaluation:
    def __init__(self):
        self.count = Counter()
        self.groups = defaultdict(Counter)
        self.slices = defaultdict(Counter)
        self.users = defaultdict(Counter)
        self.route = Counter()
        self.official = defaultdict(Counter)
        self.stages = defaultdict(Counter)
        self.funnel = Counter()

    def add(
        self,
        user: str,
        y: set,
        t: set,
        p: dict,
        f: dict,
        variants: dict,
        slices: dict,
        beam_items: set,
        g: dict,
    ):
        assert t <= y
        a, b = t.intersection(p[300]), t.intersection(f[300])
        added, lost = len(b - a), len(a - b)
        self.count.update(
            dict(
                requests=1,
                clicks=len(y),
                targets=len(t),
                eligible=int(bool(t)),
                added=added,
                lost=lost,
                common=len(a & b),
                intersection=len(set(p[300]).intersection(f[300])),
            )
        )
        self.route[added - lost] += 1
        u = self.users[user]
        u.update(dict(all=len(t), all_delta=added - lost))
        for name, ids in variants.items():
            h = len(t.intersection(ids))
            self.groups[name].update(
                dict(
                    hits=h, macro=h / len(t) if t else 0, slots=len(ids), short=int(len(ids) < 300)
                )
            )
            u[name] += h
        seen = slices["seen"]
        unseen = slices["unseen"]
        assert seen | unseen == t and not seen & unseen
        for tag, targets in slices.items():
            x = len(a & targets)
            z = len(b & targets)
            self.slices[tag].update(
                dict(
                    n=len(targets),
                    p=x,
                    f=z,
                    beam=len(beam_items & targets),
                    selected=len(targets.intersection(g)),
                )
            )
            if tag in ("seen", "unseen"):
                u[tag] += len(targets)
                u[tag + "_delta"] += z - x
        for k in (300, 50, 10):
            new, removed, common = decompose(t, p, f, k)
            x = len(t.intersection(p[k]))
            z = len(t.intersection(f[k]))
            self.stages[k].update(
                dict(
                    p=x,
                    f=z,
                    new=new,
                    removed=removed,
                    common=common,
                    macro_p=x / len(t) if t else 0,
                    macro_f=z / len(t) if t else 0,
                )
            )
        if t:
            for key, output in [("p", p), ("f", f)]:
                self.count["ndcg_" + key] += ndcg(output[10], t, 10)
        trace = funnel(t, p, f, beam_items, g)
        for key, items in zip(STAGES, trace):
            self.funnel[key] += len(items)
        return trace

    def report(self, rounds=0, seed=0):
        c = self.count
        n = c["targets"]
        q = c["requests"]
        e = c["eligible"]
        net = c["added"] - c["lost"]
        p = self.stages[300]["p"]
        assert (
            sum(self.slices[tag]["f"] - self.slices[tag]["p"] for tag in ("seen", "unseen")) == net
        )
        assert sum(self.slices[tag]["n"] for tag in ("seen", "unseen")) == n
        if n:
            assert isclose(net / n, self.stages[300]["f"] / n - p / n, abs_tol=1e-12)
        out = dict(
            counts=c,
            net=net,
            gain=ratio(net, n),
            added_rate=ratio(c["added"], n),
            loss_rate=ratio(c["lost"], n),
            lost_over_original=ratio(c["lost"], p),
            reach=ratio(n, c["clicks"]),
            eligible=ratio(e, q),
            ndcg10={key: ratio(c["ndcg_" + key], e) for key in ("p", "f")},
            ndcg_change=ratio(c["ndcg_f"] - c["ndcg_p"], e),
            groups={},
            slices={},
            stages={},
            funnel={},
            official={
                k: dict(mean=ratio(v["total"], v["valid"]), valid=v["valid"])
                for k, v in self.official.items()
            },
        )
        for name, r in self.groups.items():
            out["groups"][name] = dict(
                hits=r["hits"],
                micro=ratio(r["hits"], n),
                macro=ratio(r["macro"], e),
                all_clicks=ratio(r["hits"], c["clicks"]),
                mean_candidates=ratio(r["slots"], q),
                fill=ratio(r["slots"], 300 * q),
                short=ratio(r["short"], q),
            )
        if n and set(FACTORS) <= self.groups.keys():
            out["effects"] = effects(*(self.groups[k]["hits"] / n for k in FACTORS))
        for tag, r in self.slices.items():
            delta = r["f"] - r["p"]
            out["slices"][tag] = dict(
                counts=r,
                share=ratio(r["n"], n),
                p=ratio(r["p"], r["n"]),
                f=ratio(r["f"], r["n"]),
                absolute=ratio(delta, r["n"]),
                relative=ratio(delta, r["p"]),
                contribution=ratio(delta, n),
                fraction=ratio(delta, net),
                unstable=abs(net) <= max(1, n * 0.0001) or delta < 0 or net < 0,
                beam=ratio(r["beam"], r["n"]),
                selected=ratio(r["selected"], r["n"]),
            )
        for k, r in self.stages.items():
            delta = r["f"] - r["p"]
            assert delta == r["new"] - r["removed"] + r["common"]
            out["stages"][k] = dict(
                counts=r,
                p=ratio(r["p"], n),
                f=ratio(r["f"], n),
                gain=ratio(delta, n),
                macro_p=ratio(r["macro_p"], e),
                macro_f=ratio(r["macro_f"], e),
                all_p=ratio(r["p"], c["clicks"]),
                all_f=ratio(r["f"], c["clicks"]),
                new_survival=ratio(r["new"], c["added"]),
                old_survival=ratio(r["p"], p),
                transfer=ratio(delta, net),
            )
        last = None
        for stage in STAGES:
            v = self.funnel[stage]
            out["funnel"][stage] = dict(
                n=v,
                share=ratio(v, n),
                retain=ratio(v, last),
                loss=ratio(last - v, last) if last else None,
                absolute_loss=ratio(last - v, n) if last is not None else None,
            )
            last = v
        out["route"] = dict(
            positive=ratio(sum(v for d, v in self.route.items() if d > 0), q),
            tied=ratio(self.route[0], q),
            negative=ratio(sum(v for d, v in self.route.items() if d < 0), q),
            oracle=ratio(sum(max(0, d) * v for d, v in self.route.items()), n),
            exact_call_rate={
                str(rate): ratio(routing(self.route, rate), n)
                for rate in (0.05, 0.1, 0.25, 0.5, 1.0)
            },
        )
        out["user_bootstrap"] = bootstrap(self.users, rounds, seed)
        return out
