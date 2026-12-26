"""Single-writer temporal indexes. Readers only receive history and snapshot state."""

import json
import math
from collections import Counter, defaultdict, deque
from pathlib import Path

import faiss
import numpy as np
from sortedcontainers import SortedList

from .encoding import terms
from .utils import dump


class Trie:
    def __init__(self):
        self.buckets = defaultdict(dict)
        self.children = defaultdict(set)
        self.counts = Counter()
        self.revision = 0

    def insert(self, path: tuple, i: str):
        if len(path) != 3:
            raise ValueError(path)
        if i in self.buckets[path]:
            return
        self.buckets[path][i] = None
        self.counts[()] += 1
        for j, c in enumerate(path):
            self.children[path[:j]].add(c)
            self.counts[path[: j + 1]] += 1
        self.revision += 1

    def remove(self, path: tuple, i: str):
        if i not in self.buckets.get(path, {}):
            return
        del self.buckets[path][i]
        if not self.buckets[path]:
            del self.buckets[path]
        self.counts[()] -= 1
        for j, c in enumerate(path):
            child = path[: j + 1]
            self.counts[child] -= 1
            if not self.counts[child]:
                del self.counts[child]
                parent = path[:j]
                self.children[parent].remove(c)
                if not self.children[parent]:
                    del self.children[parent]
        self.revision += 1


class VectorIndex:
    """FAISS IP with tombstone filtering, reactivation and bounded rebuilds."""

    def __init__(self, vectors: dict, hnsw=0, ef=128):
        self.vectors = vectors
        self.hnsw, self.ef = hnsw, ef
        self.active = set()
        self.reset()

    def reset(self):
        d = len(next(iter(self.vectors.values())))
        self.index = (
            faiss.IndexHNSWFlat(d, self.hnsw, faiss.METRIC_INNER_PRODUCT)
            if self.hnsw
            else faiss.IndexFlatIP(d)
        )
        if self.hnsw:
            self.index.hnsw.efSearch = self.ef
        self.ids = []
        self.stored = set()

    def update(self, add, remove):
        self.active.difference_update(remove)
        self.active.update(add)
        if len(self.stored) > max(128, len(self.active) * 1.35):
            self.reset()
            add = self.active
        new = sorted(set(add) - self.stored)
        if new:
            self.index.add(np.stack([self.vectors[i] for i in new]))
            self.ids.extend(new)
            self.stored.update(new)

    def search(self, x: np.ndarray, k: int) -> list[dict]:
        if not self.active:
            return [{} for _ in x]
        depth = min(len(self.ids), k + 16)
        while True:
            scores, indices = self.index.search(np.ascontiguousarray(x, dtype="float32"), depth)
            out = []
            for row, ids in zip(scores, indices):
                pairs = [
                    (self.ids[j], float(s))
                    for s, j in zip(row, ids)
                    if j >= 0 and self.ids[j] in self.active
                ]
                out.append(dict(sorted(pairs, key=lambda z: (-z[1], z[0]))[:k]))
            if depth == len(self.ids) or all(len(row) >= min(k, len(self.active)) for row in out):
                return out
            depth = min(len(self.ids), 2 * depth)


class BM25:
    """Active-only document frequencies and length normalization."""

    def __init__(self, articles):
        self.postings = defaultdict(dict)
        self.length = {}
        self.total = 0
        self.words = {i: Counter(terms(a.text())) for i, a in articles.items()}
        self.cache = {}
        self.slots = {}
        self.ids = []

    def update(self, add, remove):
        for i in remove:
            self.total -= self.length.pop(i)
            for w in self.words[i]:
                del self.postings[w][i]
                if not self.postings[w]:
                    del self.postings[w]
                self.cache.pop(w, None)
        for i in add:
            if i not in self.slots:
                self.slots[i] = len(self.ids)
                self.ids.append(i)
            self.length[i] = sum(self.words[i].values())
            self.total += self.length[i]
            for w, n in self.words[i].items():
                self.postings[w][i] = n
                self.cache.pop(w, None)

    def search(self, h, k, limit=32):
        if not self.total:
            return {}
        n = len(self.length)
        query = Counter()
        for i in h:
            query.update(self.words.get(i, {}))
        idf = {
            w: math.log((n + 1) / (len(self.postings[w]) + 0.5))
            for w in query
            if w in self.postings
        }
        selected = sorted(idf, key=lambda w: -idf[w] * math.log1p(query[w]))[:limit]
        scores = np.zeros(len(self.ids), dtype=np.float32)
        for w in selected:
            if w not in self.cache:
                doc = self.postings[w]
                self.cache[w] = (
                    np.array([self.slots[i] for i in doc], dtype=np.int32),
                    np.fromiter(doc.values(), dtype=np.float32),
                    np.array([self.length[i] for i in doc], np.float32),
                )
            ids, tf, lens = self.cache[w]
            values = idf[w] * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * lens * n / self.total))
            scores[ids] += values
        matched = np.flatnonzero(scores)
        if len(matched) > k:
            cutoff = np.partition(scores[matched], -k)[-k]
            matched = matched[scores[matched] >= cutoff]
        best = sorted(matched, key=lambda j: (-scores[j], self.ids[j]))[:k]
        return {self.ids[j]: float(scores[j]) for j in best}


class Pool:
    """Inclusive left endpoint. Snapshot version changes only at group boundaries."""

    def __init__(self, articles, paths, vectors, nr, c):
        self.articles = articles
        self.paths = paths
        self.tries = {name: Trie() for name in paths}
        self.ann = VectorIndex(vectors, c["hnsw"], c["ef"])
        self.nr = VectorIndex(nr)
        self.bm = BM25(articles)
        self.window = c["hours"] * 3600
        self.tau = c["decay"] * 3600
        self.first = {}
        self.last = {}
        self.versions = Counter()
        self.queue = deque()
        self.clicks = Counter()
        self.heat = {}
        self.version = 0
        self.now = None
        self.closed = True
        self.entered = set()
        self.recent_add = []
        self._rank = defaultdict(SortedList)
        self.keys = {}

    @property
    def active(self):
        return self.ann.active

    def maintain(self, add, remove):
        for name, trie in self.tries.items():
            paths = self.paths[name]
            for i in remove:
                trie.remove(paths[i], i)
            for i in add:
                trie.insert(paths[i], i)
        self.ann.update(add, remove)
        self.nr.update(add, remove)
        self.bm.update(add, remove)
        self.entered.update(add)
        for i in remove:
            self.drop_rank(i)
        for i in add:
            self.insert_rank(i)

    def begin(self, t: int):
        if not self.closed or (self.now is not None and t <= self.now):
            raise ValueError("group all equal seconds")
        self.now = t
        self.closed = False
        expired = []
        while self.queue and self.queue[0][0] < t:
            _, i, v = self.queue.popleft()
            if self.versions[i] == v and i in self.active:
                expired.append(i)
        if expired:
            self.maintain([], expired)
        return self.version, t

    def end(self, group):
        if self.closed:
            raise ValueError("no group open")
        shows = Counter()
        clicks = Counter()
        for q in group:
            if q.t != self.now:
                raise ValueError("wrong second")
            shows.update(q.shown)
            clicks.update(q.clicks or ())
        add = []
        for i in sorted(shows):
            self.first.setdefault(i, self.now)
            self.heat[i] = self.pop(i) + 0.05 * shows[i] + clicks[i]
            self.last[i] = self.now
            self.versions[i] += 1
            if i in self.articles:
                if i not in self.active:
                    add.append(i)
                else:
                    self.drop_rank(i)
                    self.insert_rank(i)
                if self.window:
                    self.queue.append((self.now + self.window, i, self.versions[i]))
        self.clicks.update(clicks)
        self.recent_add = add
        self.maintain(add, [])
        if len(self.queue) > 4 * len(self.active) + 1024:
            self.queue = deque(e for e in self.queue if self.versions[e[1]] == e[2])
        self.version += 1
        self.closed = True

    def pop(self, i):
        return self.heat.get(i, 0.0) * math.exp((self.last.get(i, self.now) - self.now) / self.tau)

    def drop_rank(self, i):
        key = self.keys.pop(i)
        for cat in (None, self.articles[i].category):
            self._rank[cat].remove(key)

    def insert_rank(self, i):
        # The decay factor exp(-now/tau) is common across articles.
        key = (-(math.log(self.heat[i]) + self.last[i] / self.tau), i)
        self.keys[i] = key
        for cat in (None, self.articles[i].category):
            self._rank[cat].add(key)

    def popular(self, k):
        return {i: self.pop(i) for _, i in self._rank[None][:k]}

    def category(self, cat, k):
        return [i for _, i in self._rank[cat][:k]]

    def reason(self, i):
        if i not in self.articles:
            return "missing"
        if i not in self.first:
            return "first"
        if i not in self.active and (not self.window or self.now - self.last[i] <= self.window):
            return "missing"
        return "active" if i in self.active else "expired"

    def snapshot(self, path: Path, version: str):
        if not self.closed:
            raise ValueError("only checkpoint committed groups")
        dump(
            path,
            dict(
                config=version,
                active=[i for i in self.ann.ids if i in self.active],
                order={
                    n: [i for bucket in tr.buckets.values() for i in bucket]
                    for n, tr in self.tries.items()
                },
                entered=sorted(self.entered),
                state={
                    k: getattr(self, k)
                    for k in ("first", "last", "versions", "clicks", "heat", "version", "now")
                },
            ),
        )

    def restore(self, path: Path, version: str):
        obj = json.loads(path.read_text())
        if self.now is not None or obj["config"] != version:
            raise ValueError("snapshot mismatch")
        self.__dict__.update(obj["state"])
        self.clicks = Counter(self.clicks)
        self.versions = Counter(self.versions)
        self.maintain(obj["active"], [])
        # Preserve FAISS insertion order for tied inner products.
        for index in (self.ann, self.nr):
            index.reset()
            index.ids = obj["active"].copy()
            index.stored = set(index.ids)
            if index.ids:
                index.index.add(np.stack([index.vectors[i] for i in index.ids]))
        self.entered = set(obj["entered"])
        for name, ids in obj["order"].items():
            trie = self.tries[name] = Trie()
            for i in ids:
                trie.insert(self.paths[name][i], i)
        if self.window:
            self.queue = deque(
                sorted((self.last[i] + self.window, i, self.versions[i]) for i in self.active)
            )
