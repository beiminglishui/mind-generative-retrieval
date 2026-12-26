import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .generation import history


@dataclass
class Profile:
    ids: tuple
    vector: np.ndarray
    categories: Counter
    entities: set


def profile(ids: tuple, pool) -> Profile:
    vectors = pool.ann.vectors
    known = [i for i in ids if i in vectors]
    v = np.zeros_like(next(iter(vectors.values())))
    for i in known:
        v += vectors[i]
    v /= max(float(np.linalg.norm(v)), 1e-8)
    return Profile(
        ids,
        v,
        Counter(pool.articles[i].category for i in known),
        {e for i in known for e in pool.articles[i].entities},
    )


def signals(u: Profile, i: str, pool, c) -> tuple:
    a = pool.articles[i]
    sim = float(u.vector @ pool.ann.vectors[i])
    overlap = len(a.entities & u.entities) / max(1, len(a.entities | u.entities))
    fresh = math.exp(-(pool.now - pool.first[i]) / (3600 * c["fresh"]))
    return (
        sim,
        overlap,
        fresh,
        u.categories[a.category] / max(len(u.ids), 1),
        math.log1p(pool.pop(i)),
    )


def baseline(users: list, pool, nrms, c, timer, k=None) -> list:
    depth = k or c["wide"]
    with timer("ann"):
        ann = pool.ann.search(np.stack([u.vector for u in users]), depth)
    with timer("nrms"):
        nr = pool.nr.search(nrms.users([u.ids for u in users], pool.nr.vectors), depth)
    pop = pool.popular(depth)
    result = []
    for j, u in enumerate(users):
        category = {}
        for cat, count in u.categories.most_common():
            for i in pool.category(cat, depth):
                category[i] = count + pool.pop(i) / (1 + pool.pop(i))
                if len(category) == depth:
                    break
            if len(category) == depth:
                break
        with timer("bm25"):
            bm = pool.bm.search(u.ids, depth, c["query_terms"])
        result.append(
            dict(
                pop=pop,
                category=category,
                bm25=bm,
                nrms=nr[j],
                ann=ann[j] if u.ids and u.vector.any() else {},
            )
        )
        if not u.ids or not nr[j] or not any(nr[j].values()):
            result[-1]["nrms"] = {}
    return result


def select(u: Profile, beam: list, trie, pool, c) -> tuple:
    """Cheap round-robin across ranked paths, then exact weighted rescoring."""
    stats = Counter(paths=len(beam), scanned=0, visible=0, scored=0, kept=0, effective=0)
    scans = []
    for rank, (p, lp) in enumerate(beam, 1):
        bucket = trie.buckets.get(p, {})
        ids = reversed(bucket) if c["scan_order"] == "recent_entry" else iter(bucket)
        scans.append((rank, lp, ids))
    chosen = []
    while scans and stats["scanned"] < c["scan"]:
        remaining = []
        for rank, lp, ids in scans:
            if stats["scanned"] >= c["scan"]:
                break
            i = next(ids, None)
            if i is None:
                continue
            remaining.append((rank, lp, ids))
            stats["scanned"] += 1
            if i in pool.active:
                stats["visible"] += 1
                if len(chosen) < c["exact"]:
                    chosen.append((rank, lp, i))
        scans = remaining
    buckets = {}
    alpha, beta, gamma, delta = c["score"]
    for rank, lp, i in chosen:
        sim, overlap, fresh, _, _ = signals(u, i, pool, c)
        score = alpha * lp + beta * sim + gamma * overlap + delta * fresh
        buckets.setdefault(rank, []).append((-score, i, lp))
    stats["scored"] = len(chosen)
    pairs = []
    detail = {}
    for rank, items in buckets.items():
        for pos, (neg, i, lp) in enumerate(sorted(items)[: c["cap"]], 1):
            pairs.append((neg, i))
            detail[i] = (lp, rank, pos)
    stats["kept"] = len(pairs)
    g = {i: -v for v, i in sorted(pairs)}
    stats["effective"] = len(g)
    return g, detail, stats


def generate(users, model, name, pool, c, timer):
    trie = pool.tries[name]
    with timer("decode"):
        beams = model.search(
            [history(u.ids, pool.paths[name]) for u in users], trie, c["beam"], c["trie"]
        )
    with timer("bucket"):
        return [(*select(u, b, trie, pool, c), b) for u, b in zip(users, beams)]
