"""Serial, warm, single-request measurement on matched snapshots."""

from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from time import perf_counter_ns

import numpy as np
import psutil
import torch

from .fusion import FIVE, SIX, fuse
from .indexing import VectorIndex
from .ranking import rank
from .retrieval import baseline, generate, profile
from .utils import ratio


class Timer:
    def __init__(self, device: str):
        self.device = device
        self.values = defaultdict(list)
        self.gpu = device.startswith("cuda")
        self.rss = 0

    def sync(self):
        if self.gpu:
            torch.cuda.synchronize(self.device)

    @contextmanager
    def __call__(self, name):
        self.sync()
        start = perf_counter_ns()
        yield
        self.sync()
        self.values[name].append((perf_counter_ns() - start) / 1e6)

    def summary(self):
        return {
            k: dict(
                n=len(v),
                p50=float(np.percentile(v, 50)),
                p95=float(np.percentile(v, 95)),
                p99=float(np.percentile(v, 99)),
                calls_per_second=ratio(1000 * len(v), sum(v)),
            )
            for k, v in self.values.items()
            if v
        }


def retention(small, reference, baseline):
    return ratio(small - baseline, reference - baseline)


def frontier(rows):
    return [
        k
        for k, (x, y) in rows.items()
        if not any(a <= x and b >= y and (a < x or b > y) for a, b in rows.values())
    ]


class Benchmark:
    def __init__(self, c, seen, ranking_config):
        self.ranking_config = ranking_config
        self.c = c
        self.seen = seen
        self.timers = {w: Timer(c["device"]) for w in c["beams"]}
        self.stats = defaultdict(Counter)
        self.calls = 0
        self.exact = None
        self.prev = set()
        self.process = psutil.Process()
        self.logs = []
        if c["device"].startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(c["device"])

    def measure(self, q, pool, nrms, model, ranker):
        if self.calls >= self.c["warmup"] + self.c["measure"]:
            return
        warm = self.calls < self.c["warmup"]
        self.calls += 1
        t = q.clicks & pool.active
        new = t - self.seen
        if self.exact is None:
            self.exact = VectorIndex(pool.ann.vectors)
        if getattr(self, "tick", None) != pool.now:
            self.exact.update(pool.active - self.prev, self.prev - pool.active)
            self.prev = pool.active.copy()
            self.tick = pool.now
        # Rotate order, replay each system independently. Exclude trace IO and metrics.
        order = list(self.timers)
        shift = self.calls % len(order)
        for w in order[shift:] + order[:shift]:
            timer = self.timers[w]
            c = dict(self.c, beam=w)
            clock = nullcontext if warm else timer
            outputs = {}
            # Avoid extra CUDA fences inside one arm of the paired latency measurement.
            for use_g in [True, False] if self.calls % 2 else [False, True]:
                with clock("six" if use_g else "five"):
                    u = profile(q.history, pool)
                    ch = baseline([u], pool, nrms, c, nullcontext, c["depth"])[0]
                    if use_g:
                        ch["g"] = generate([u], model, "semantic", pool, c, nullcontext)[0][0]
                    ids = fuse(ch, pool.active, c, SIX if use_g else FIVE)
                    outputs[use_g] = rank(ids, ranker, ch, {}, u, pool, self.ranking_config)
            # Separate pass for component attribution on exactly the same snapshot.
            ch = baseline([u], pool, nrms, c, clock, c["depth"])[0]
            with clock("generation"):
                g, _, stats, beam = generate([u], model, "semantic", pool, c, clock)[0]
            with clock("fusion"):
                fuse(dict(ch, g=g), pool.active, c)
            if warm:
                continue
            timer.rss = max(timer.rss, self.process.memory_info().rss)
            r = self.stats[w]
            r.update(stats)
            paths = {p for p, _ in beam}
            r.update(
                dict(
                    requests=1,
                    n=len(t),
                    unseen=len(new),
                    path_hits=sum(pool.paths["semantic"][i] in paths for i in t),
                    p=len(t.intersection(outputs[False][300])),
                    f=len(t.intersection(outputs[True][300])),
                    top10=len(t.intersection(outputs[True][10])),
                    new=len(new.intersection(outputs[True][300])),
                )
            )
            if ch["ann"]:
                with timer("flat_reference"):
                    ref = self.exact.search(u.vector[None, :], c["depth"])[0]
                r.update(dict(ann_total=len(ref), ann_common=len(ref.keys() & ch["ann"].keys())))
            self.logs.append(
                dict(
                    id=q.id,
                    width=w,
                    ms={k: v[-1] for k, v in timer.values.items() if k != "flat_reference"},
                    work=dict(stats),
                )
            )

    def report(self):
        rows = {}
        points = {}
        ref = self.stats[20]
        for w, timer in self.timers.items():
            r = self.stats[w]
            if not r["requests"]:
                continue
            times = timer.summary()
            rows[w] = dict(
                ms=times,
                counts=r,
                recall300=ratio(r["f"], r["n"]),
                recall10=ratio(r["top10"], r["n"]),
                unseen=ratio(r["new"], r["unseen"]),
                path=ratio(r["path_hits"], r["n"]),
                five=ratio(r["p"], r["n"]),
                ann_overlap=ratio(r["ann_common"], r["ann_total"]),
                rss_sample_max_bytes=timer.rss,
                per_request={
                    k: ratio(r[k], r["requests"])
                    for k in ("paths", "scanned", "visible", "scored", "kept", "effective")
                },
                retention_vs20=retention(r["f"], ref["f"], r["p"]) if ref["requests"] else None,
            )
            if r["n"]:
                points[w] = (times["six"]["p99"], rows[w]["recall300"])
        mem = self.process.memory_info()
        if hasattr(mem, "peak_wset"):
            peak = mem.peak_wset
        else:
            import resource
            import sys

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
                1 if sys.platform == "darwin" else 1024
            )
        return dict(
            process_peak_bytes=peak,
            rows=rows,
            pareto=frontier(points),
            gpu_peak_bytes=torch.cuda.max_memory_allocated(self.c["device"])
            if self.c["device"].startswith("cuda")
            else None,
        )
