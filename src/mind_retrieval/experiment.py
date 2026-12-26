"""Frozen-candidate comparisons, D2 selection, and D3 target tracing."""

import json
from collections import Counter
from contextlib import nullcontext

import pyarrow as pa
import pyarrow.parquet as pq

from .benchmark import Benchmark
from .evaluation import Evaluation, official
from .fusion import BASE, FIVE, SIX, fuse, matched
from .ranking import rank
from .retrieval import baseline, generate, profile
from .utils import ratio


def patch(c, trial):
    cfg = {**c, **{k: v for k, v in trial.items() if k != "g"}}
    cfg["weights"] = dict(c["weights"], g=trial.get("g", c["weights"]["g"]))
    return cfg


class Selector:
    def __init__(self, c):
        self.c = c
        self.options = dict(B=[dict(c, weights={**c["weights"], **d}) for d in c["retune"]])
        self.options["five"] = self.options["B"]
        self.options["six"] = [patch(c, d) for d in c["grid"]]
        self.counts = {name: [0] * len(opts) for name, opts in self.options.items()}
        self.n = 0

    def score(self, block, users, channels, model, pool):
        for name, configs in self.options.items():
            for j, c in enumerate(configs):
                extra = (
                    generate(users, model, "semantic", pool, c, nullcontext)
                    if name == "six"
                    else None
                )
                for k, (q, ch) in enumerate(zip(block, channels)):
                    if extra:
                        ch = dict(ch, g=extra[k][0])
                    ids = fuse(ch, pool.active, c, dict(B=BASE, five=FIVE, six=SIX)[name])
                    self.counts[name][j] += len(q.clicks.intersection(ids))
        self.n += sum(len(q.clicks & pool.active) for q in block)

    def lock(self):
        if not self.n:
            raise ValueError("D2 has no reachable targets")
        return {
            name: self.options[name][hits.index(max(hits))] for name, hits in self.counts.items()
        }


class Traces:
    def __init__(self, path):
        self.schema = pa.schema(
            [
                ("id", pa.string()),
                ("user", pa.string()),
                ("second", pa.int64()),
                ("snapshot", pa.int64()),
                ("payload", pa.string()),
            ]
        )
        self.writer = pq.ParquetWriter(path, self.schema, compression="zstd")
        self.rows = []

    def add(self, q, pool, obj):
        self.rows.append(
            dict(
                id=q.id,
                user=q.user,
                second=q.t,
                snapshot=pool.version,
                payload=json.dumps(obj, separators=(",", ":")),
            )
        )
        if len(self.rows) >= 256:
            self.flush()

    def flush(self):
        if self.rows:
            self.writer.write_table(pa.Table.from_pylist(self.rows, self.schema))
        self.rows.clear()

    def close(self):
        self.flush()
        self.writer.close()


def target_slices(t, pool, seen, system, known_paths):
    result = {
        "seen": t & seen,
        "unseen": t - seen,
        "system_unseen": t - system,
        "zero_click": {i for i in t if not pool.clicks[i]},
    }
    for left, right in [(0, 1), (1, 6), (6, 24), (24, float("inf"))]:
        result[f"age_{left}_{right}"] = {
            i for i in t if left * 3600 <= pool.now - pool.first[i] < right * 3600
        }
    for known in (True, False):
        result["unseen_old_path" if known else "unseen_new_path"] = {
            i for i in t - seen if (pool.paths["semantic"][i] in known_paths) == known
        }
    return result


class Holdout:
    def __init__(self, locked, heads, rankers, seen, system, known, folder):
        self.locked = locked
        self.c = locked["six"]
        self.fixed = locked["mechanism"]
        self.heads = heads
        self.rankers = rankers
        self.seen, self.system, self.known = seen, system, known
        self.eval = Evaluation()
        self.bench = Benchmark(self.c, seen, self.fixed)
        self.traces = Traces(folder / "targets.parquet")
        self.path_hits = Counter()
        self.work = Counter()
        self.cross = Counter()
        self.reasons = Counter()
        self.coverage = {"p": set(), "f": set()}
        self.opportunities = set()

    def block(self, rows, pool, nrms):
        users = [profile(q.history, pool) for q in rows]
        base = baseline(users, pool, nrms, self.c, nullcontext)
        generations = {
            key: generate(users, model, name, pool, self.fixed, nullcontext)
            for key, (name, model) in self.heads.items()
        }
        model = self.heads["semantic_ar"][1]
        generations["main"] = (
            generations["semantic_ar"]
            if self.c == self.fixed
            else generate(users, model, "semantic", pool, self.c, nullcontext)
        )
        for w in self.c["beams"]:
            generations[f"beam_{w}"] = (
                generations["main"]
                if w == self.c["beam"]
                else generate(users, model, "semantic", pool, dict(self.c, beam=w), nullcontext)
            )
        for j, (q, u, ch) in enumerate(zip(rows, users, base)):
            self.request(q, u, ch, {k: v[j] for k, v in generations.items()}, pool)
            self.bench.measure(q, pool, nrms, model, self.rankers[0])

    def request(self, q, u, ch, generated, pool):
        c = self.c
        active = pool.active
        g, detail, stats, beam = generated["main"]
        ch = dict(ch, g=g)
        p = fuse(ch, active, c, FIVE)
        f = fuse(ch, active, c)
        assert list(p.items()) == list(fuse(ch, active, patch(c, {"g": 0})).items())
        control, shortfall = matched(ch, active, c)
        self.work["matched_shortfall"] += shortfall
        variants = {
            "B+ANN-matched": control,
            "B": fuse(ch, active, c, BASE),
            "B-tuned": fuse(ch, active, self.locked["B"], BASE),
            "B-wide": fuse(ch, active, c, BASE, True),
            "B+ANN": p,
            "B+ANN-tuned": fuse(ch, active, self.locked["five"], FIVE),
            "B+ANN-wide": fuse(ch, active, c, FIVE, True),
            "B+G": fuse(ch, active, c, BASE + ("g",)),
            "B+ANN+G": f,
            "G": dict(list(g.items())[:300]),
            "ANN": dict(list(ch["ann"].items())[: c["depth"]]),
        }
        for name, (cand, _, _, _) in generated.items():
            if name == "main":
                continue
            cfg = self.fixed if name in self.heads else c
            variants[name] = fuse(dict(ch, g=cand), active, cfg)
        ranked = []
        for extra, models in enumerate(self.rankers):
            ranked.append(
                [
                    rank(ids, models, ch, d, u, pool, self.fixed, bool(extra))
                    for ids, d in ((p, {}), (f, detail))
                ]
            )
        # Labels and current slate enter only after dynamic predictions.
        y = q.clicks
        t = y & active
        self.reasons.update(pool.reason(i) for i in y)
        self.work["raw_visible_targets"] += sum(
            i in pool.last and (not pool.window or pool.last[i] >= pool.now - pool.window)
            for i in y
        )
        if not self.opportunities:
            self.opportunities.update(active)
        self.opportunities.update(i for i in pool.recent_add if i in active)
        for j, outputs in enumerate(ranked):
            for key, out in zip(("p", "f"), outputs):
                for k in (50, 10):
                    self.cross[f"{j}_{key}_{k}"] += len(t.intersection(out[k]))
                self.coverage[key].update(out[300])
        self.work.update(stats)
        self.work.update(
            five_raw=sum(min(c["depth"], len(ch[k])) for k in FIVE),
            six_raw=sum(min(c["depth"], len(ch[k])) for k in SIX),
            five_wide_raw=sum(len(ch[k]) for k in FIVE),
        )
        ann = variants["ANN"].keys()
        self.work.update(
            ann_g_overlap=len(ann & g.keys()), ann_g_target_overlap=len(t & ann & g.keys())
        )
        for key, (_, _, _, b) in generated.items():
            paths = {path for path, _ in b}
            mapping = pool.paths[self.heads[key][0] if key in self.heads else "semantic"]
            self.path_hits[key] += sum(mapping[i] in paths for i in t)
        beam_paths = {p for p, _ in beam}
        passed = {i for i in t if pool.paths["semantic"][i] in beam_paths}
        slices = target_slices(t, pool, self.seen, self.system, self.known)
        if not q.history:
            slices["empty_history"] = t
        left, right = ranked[0]
        trace = self.eval.add(q.user, y, t, left, right, variants, slices, passed, g)
        scores = {
            i: float(pool.ann.vectors[i] @ u.vector) if i in pool.ann.vectors else -2.0
            for i in q.shown
        }
        for name, v in official(scores, y).items():
            if v is not None:
                self.eval.official[name].update(total=v, valid=1)
        obj = dict(history=q.history, beam=beam, work=stats, targets={})
        for i in sorted(y):
            obj["targets"][i] = dict(
                reason=pool.reason(i),
                first=pool.first.get(i),
                last=pool.last.get(i),
                prior_clicks=pool.clicks[i],
                unseen=i not in self.seen,
                system_unseen=i not in self.system,
                path=pool.paths["semantic"].get(i),
                in_beam=i in passed,
                detail=detail.get(i),
                funnel=[i in s for s in trace],
                p=[v.index(i) + 1 if i in v else None for v in left.values()],
                f=[v.index(i) + 1 if i in v else None for v in right.values()],
                hits=[key for key, ids in variants.items() if i in ids],
            )
        if c["trace"] == "full":
            obj.update(channels=ch, ranked=ranked, detail=detail, rrf=[p, f])
        self.traces.add(q, pool, obj)

    def finish(self, pool):
        self.traces.close()
        r = self.eval.report(self.c["bootstrap"], self.c["seed"])
        n = r["counts"]["targets"]
        r.update(
            benchmark=self.bench.report(),
            path_hit={k: ratio(v, n) for k, v in self.path_hits.items()},
            cross_ranker_recall={k: ratio(v, n) for k, v in self.cross.items()},
            work=self.work,
            reasons=self.reasons,
            catalog_coverage={
                k: ratio(len(v), len(self.opportunities)) for k, v in self.coverage.items()
            },
        )
        if n:
            h = r["groups"]
            r["nonadditivity"] = (
                h["B+ANN"]["hits"] + h["B+G"]["hits"] - h["B"]["hits"] - h["B+ANN+G"]["hits"]
            ) / n
            if len(self.rankers) > 1:
                r["ranker_interaction"] = {
                    k: (
                        self.cross[f"1_f_{k}"]
                        - self.cross[f"1_p_{k}"]
                        - self.cross[f"0_f_{k}"]
                        + self.cross[f"0_p_{k}"]
                    )
                    / n
                    for k in (50, 10)
                }
        for known in (True, False):
            ids = {
                i
                for i in pool.first.keys() - self.seen
                if i in pool.articles and (pool.paths["semantic"][i] in self.known) == known
            }
            r["entry_old_path" if known else "entry_new_path"] = dict(
                attempts=len(ids),
                entered=len(ids & pool.entered),
                rate=ratio(len(ids & pool.entered), len(ids)),
            )
        return r
