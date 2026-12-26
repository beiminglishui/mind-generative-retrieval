"""One chronological run with content caches and immutable D2 choices."""

import json
import logging
import platform
import subprocess
from collections import Counter
from contextlib import nullcontext
from importlib.metadata import version as package_version
from pathlib import Path

import faiss
import lightgbm as lgb
import numpy as np
import torch

from .benchmark import Timer
from .data import news, requests, scan, seconds, windows
from .encoding import Encoder, terms
from .experiment import Holdout, Selector
from .fusion import FIVE, fuse
from .indexing import Pool
from .quantization import assignment, diagnostics
from .ranking import Samples
from .report import render
from .retrieval import baseline, generate, profile
from .training import train_head, upstream
from .utils import batches, digest, dump, sha


def metadata():
    code = Path(__file__).parent
    git = (
        subprocess.run(["git", "rev-parse", "HEAD"], cwd=code, capture_output=True, text=True)
        if (code.parent.parent / ".git").exists()
        else None
    )
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        processor=platform.processor(),
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        packages={
            k: package_version(k)
            for k in (
                "torch",
                "transformers",
                "numpy",
                "faiss-cpu",
                "duckdb",
                "pyarrow",
                "lightgbm",
                "scikit-learn",
                "sortedcontainers",
            )
        },
        commit=git.stdout.strip() if git else None,
        source={p.name: sha(p) for p in sorted(code.glob("*.py"))},
    )


def add_articles(items, encoder, vectors, rq, vocab, nrms, nr, semantic, c, timer):
    """Encode an arbitrary batch with all fitted weights frozen."""
    nrms.add(items)
    for keys in batches(sorted(items), c["batch"]):
        with timer("content_batch"):
            vectors.update(encoder.vectors(items, keys, c["batch"]))
        with timer("rq_batch"):
            x = torch.from_numpy(np.stack([vectors[i] for i in keys])).to(c["device"])
            semantic.update(zip(keys, map(vocab.tokens, rq.quantize(x).tolist())))
        nr.update(nrms.vectors(keys, c["batch"]))


def run(root: Path, out: Path, c: dict, prepared=None, synthetic=False, cache=None):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(c["threads"])
    faiss.omp_set_num_threads(c["threads"])
    if any(set(row) - {"beam", "cap", "fresh", "g", "exact", "scan"} for row in c["grid"]):
        raise ValueError("D2 may tune only the generation channel")
    if min(c[k] for k in ("batch", "depth", "beam", "cap", "decay", "fresh", "epochs")) <= 0:
        raise ValueError("positive limits required")
    if c["encoder"]["backend"] == "hash" and not synthetic:
        logging.warning(
            "Hash encoder selected for user supplied input. Use a frozen semantic encoder for substantive experiments."
        )
    if not 0 <= c["history"] <= 50 or c["wide"] < c["depth"] or c["hours"] < 0:
        raise ValueError("invalid retrieval limits")
    if c["device"].startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable, set device=cpu")
    table = prepared or out / "prepared"
    if prepared:
        quality = json.loads((table / "quality.json").read_text(encoding="utf8"))
        for part in ("train", "dev"):
            if any(
                sha(file) != quality[part][key]
                for file, key in [
                    (root / part / "news.tsv", "news_hash"),
                    (root / part / "behaviors.tsv", "behavior_hash"),
                    (table / (part + ".parquet"), "parquet_hash"),
                ]
            ):
                raise ValueError("stale preprocessing")
    else:
        quality = scan(root, table, c["confidence"])
    bounds = windows(quality, c["cuts"])

    def stream(name):
        return requests(table, bounds[name], "dev" if name == "D3" else "train", c["history"])

    articles = news(root / "train/news.tsv", Counter(), c["confidence"])
    timer = Timer(c["device"])
    encoder = Encoder(c["encoder"], cache or out / "vectors.db", c["device"])
    env = metadata()
    ver = digest([synthetic, quality, c, encoder.version, env["source"], env["packages"]])
    if (out / "manifest.json").exists() and json.loads(
        (out / "manifest.json").read_text(encoding="utf8")
    )["version"] != ver:
        raise ValueError("use a new output directory for changed inputs")
    dump(
        out / "manifest.json",
        dict(
            version=ver,
            synthetic=synthetic,
            environment=env,
            config=c,
            bounds=bounds,
            data=quality,
            encoder=encoder.version,
        ),
    )
    lineage = {}
    seen = set()
    for mode in ("fit", "valid"):
        excluded = Counter()
        roles = {k: set() for k in ("history", "shown", "supervision")}
        for q in stream(mode):
            if not q.clicks:
                excluded["no_click"] += 1
            elif not q.clicks <= articles.keys():
                excluded["missing_clicked_metadata"] += 1
            elif not any(i in articles and i not in q.clicks for i in q.shown):
                excluded["nrms_no_negative"] += 1
            roles["history"].update(q.history)
            roles["shown"].update(q.shown)
            roles["supervision"].update(q.clicks)
        lineage[mode] = {k: sorted(v) for k, v in roles.items()}
        lineage[mode]["excluded"] = excluded
        current = set.union(*roles.values())
        if mode == "fit":
            fit_ids = current & articles.keys()
        seen.update(current)
    system = seen.copy()
    val_ids = (seen & articles.keys()) - fit_ids
    rq_fit = fit_ids.copy()
    if not val_ids:
        # A closed catalogue can have no D0 validation-only items.
        hold = sorted(fit_ids)[::10]
        val_ids = set(hold)
        rq_fit -= val_ids
    if not rq_fit or not val_ids:
        raise ValueError("insufficient D0 metadata")
    lineage.update(rq_fit=sorted(rq_fit), rq_valid=sorted(val_ids), recall_seen=sorted(seen))
    dump(out / "lineage.json", lineage)
    vectors = {}
    for ids in (sorted(fit_ids), sorted(articles.keys() - fit_ids)):
        for block in batches(ids, c["batch"]):
            with timer("content_batch"):
                vectors.update(encoder.vectors(articles, block, c["batch"]))
    vocab, rq, semantic, nrms = upstream(
        c, out, ver, stream, articles, vectors, rq_fit, val_ids, fit_ids
    )
    nr = nrms.vectors(articles, c["batch"])
    modes = {"semantic": ("semantic", c["seed"]), "random": ("random", c["seed"])}
    for s in c["permutations"]:
        modes[f"perm_{s}"] = ("permutation", s)

    def mappings():
        return {
            name: assignment(semantic, fit_ids, vocab, mode, s) for name, (mode, s) in modes.items()
        }

    paths = mappings()
    heads = {}
    for name in modes:
        for ar in [True] if name.startswith("perm_") else [True, False]:
            key = name + ("_ar" if ar else "_flat")
            heads[key] = (name, train_head(c, out, ver, stream, vocab, paths[name], key, ar))
    model = heads["semantic_ar"][1]
    pool = Pool(articles, paths, vectors, nr, c)
    checkpoint = out / "d2.snapshot.json"
    if checkpoint.exists() and not c["hnsw"]:
        logging.info("Restoring committed D2 state")
        pool.restore(checkpoint, ver)
        locked = json.loads((out / "locked.json").read_text(encoding="utf8"))["configs"]
        system = set(json.loads((out / "system.json").read_text(encoding="utf8"))["system_seen"])
        rankers = [
            [lgb.Booster(model_file=str(out / f"{name}.{k}.txt")) for k in (50, 10)]
            for name in (["original", "extended"] if c["synergy"] else ["original"])
        ]
    else:
        samples = [Samples(out, "original", False)]
        if c["synergy"]:
            samples.append(Samples(out, "extended", True))
        selector = Selector(c)
        for stage in ("D0", "D1", "D2"):
            logging.info("replay %s", stage)
            count = 0
            for t, group in seconds(stream(stage)):
                pool.begin(t)
                count += len(group)
                if stage != "D0":
                    for block in batches(group, c["batch"]):
                        for q in block:
                            system.update(q.shown)
                            system.update(q.history)
                        users = [profile(q.history, pool) for q in block]
                        channels = baseline(users, pool, nrms, c, nullcontext, c["depth"])
                        if stage == "D2":
                            selector.score(block, users, channels, model, pool)
                            continue
                        if c["synergy"]:
                            extra = generate(users, model, "semantic", pool, c, nullcontext)
                        for j, (q, u, ch) in enumerate(zip(block, users, channels)):
                            samples[0].collect(
                                q, fuse(ch, pool.active, c, FIVE), ch, {}, u, pool, c
                            )
                            if c["synergy"]:
                                g, detail, _, _ = extra[j]
                                six = dict(ch, g=g)
                                samples[1].collect(
                                    q, fuse(six, pool.active, c), six, detail, u, pool, c
                                )
                pool.end(group)
            if not count:
                raise ValueError(f"empty {stage}")
            if stage == "D1":
                rankers = [s.train(c) for s in samples]
        locked = selector.lock()
        locked["mechanism"] = c
        dump(
            out / "locked.json",
            dict(
                configs=locked,
                d2_hits=selector.counts,
                d2_targets=selector.n,
                ranker_groups=[len(s.groups) for s in samples],
                training_channels=["five", "six"][: len(samples)],
            ),
        )
        dump(out / "system.json", dict(system_seen=sorted(system)))
        pool.snapshot(out / "d2.snapshot.json", ver)
    logging.info("D3: locked dev evaluation")
    dev = news(root / "dev/news.tsv", Counter(), c["confidence"])
    new = {i: a for i, a in dev.items() if i not in articles}
    add_articles(new, encoder, vectors, rq, vocab, nrms, nr, semantic, c, timer)
    articles.update(new)
    pool.bm.words.update({i: Counter(terms(a.text())) for i, a in new.items()})
    paths.update(mappings())
    dump(out / "paths.json", paths)
    known = {semantic[i] for i in fit_ids}
    evaluate = Holdout(locked, heads, rankers, seen, system, known, out)
    for t, group in seconds(stream("D3")):
        with timer("expiry_group"):
            pool.begin(t)
        for block in batches(group, c["batch"]):
            evaluate.block(block, pool, nrms)
        with timer("insert_group"):
            pool.end(group)
    result = evaluate.finish(pool)
    result.update(
        synthetic=synthetic,
        version=ver,
        index_ms=timer.summary(),
        cache=dict(hits=encoder.hits, misses=encoder.misses),
    )
    dump(out / "timings.json", evaluate.bench.logs)
    dump(
        out / "diagnostics.json",
        {
            n: diagnostics(p, vectors, vocab, fit_ids, pool.active, c["seed"], seen)
            for n, p in paths.items()
        },
    )
    dump(
        out / "models.json", {p.name: sha(p) for p in out.iterdir() if p.suffix in (".pt", ".txt")}
    )
    dump(out / "report.json", result)
    (out / "report.md").write_text(render(result), encoding="utf8")
    encoder.db.close()
    return result
