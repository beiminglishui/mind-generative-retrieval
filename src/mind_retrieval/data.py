"""MIND ingest. Times are naive log clock seconds, independent of machine TZ."""

import json
import random
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import groupby
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from .utils import dump, sha

EPOCH = datetime(1970, 1, 1)
FMT = "%m/%d/%Y %I:%M:%S %p"


@dataclass(frozen=True)
class Article:
    category: str
    sub: str
    title: str
    abstract: str
    title_entities: tuple
    abstract_entities: tuple

    @property
    def entities(self) -> frozenset:
        return frozenset(k for k, _, _ in self.title_entities + self.abstract_entities)

    def text(self) -> str:
        names = sorted({name for _, name, _ in self.title_entities + self.abstract_entities})
        return " ".join(
            f"{self.title} | {self.abstract} | {self.category} {self.sub} | {' '.join(names)}".split()
        )


def entities(raw: str, quality: Counter, threshold: float) -> tuple:
    if not raw.strip():
        quality["empty_entities"] += 1
        return ()
    try:
        rows = json.loads(raw)
        if not isinstance(rows, list):
            raise ValueError
    except ValueError:
        quality["invalid_entities"] += 1
        return ()
    result = []
    for row in rows:
        try:
            score = float(row["Confidence"])
            key = row["WikidataId"]
            if key and threshold <= score <= 1:
                result.append((str(key), str(row.get("Label") or key), score))
        except (KeyError, ValueError, TypeError):
            quality["invalid_entities"] += 1
    return tuple(result)


def news(path: Path, quality: Counter, threshold=0.8) -> dict[str, Article]:
    out = {}
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) != 8 or not cols[0]:
                quality["bad_news"] += 1
                continue
            i, c, s, t, a, _, e, h = cols
            if not t.strip() and not a.strip():
                quality["no_text"] += 1
                continue
            if not a:
                quality["no_abstract"] += 1
            item = Article(
                c, s, t, a, entities(e, quality, threshold), entities(h, quality, threshold)
            )
            if i in out:
                quality["duplicate_news" if out[i] == item else "conflicting_news"] += 1
            else:
                out[i] = item
    return out


@dataclass(frozen=True, slots=True)
class Request:
    id: str
    user: str
    t: int
    history: tuple[str, ...]
    shown: tuple[str, ...]
    clicks: frozenset[str] | None


def parse(line: str, part: str, quality: Counter) -> Request:
    key, u, time, h, items = line.rstrip("\r\n").split("\t")
    if not key or not u or not items.strip():
        raise ValueError("missing request fields")
    t = int((datetime.strptime(time, FMT) - EPOCH).total_seconds())
    labels = {}
    for pair in items.split():
        i, sep, y = pair.rpartition("-")
        if not sep:
            i, y = pair, None
        if not i or y not in (None, "0", "1"):
            raise ValueError("invalid label")
        if i in labels:
            quality["duplicate_item"] += 1
            if labels[i] != y:
                raise ValueError("conflicting labels")
        labels[i] = y
    if None in labels.values() and set(labels.values()) != {None}:
        raise ValueError("mixed labels")
    clicks = (
        None if None in labels.values() else frozenset(i for i, y in labels.items() if y == "1")
    )
    if not h:
        quality["empty_history"] += 1
    return Request(part + "/" + key, u, t, tuple(h.split()[-50:]), tuple(labels), clicks)


def scan(root: Path, out: Path, threshold=0.8) -> dict:
    """Write sorted partitions using external sort. Duplicate IDs keep first row."""
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    catalog = {}
    db = duckdb.connect()
    db.execute("SET memory_limit='2GB'")
    db.execute("SET threads=2")
    db.execute("SET preserve_insertion_order=true")
    for part in ("train", "dev", "test"):
        base = root / part
        if part == "test" and not base.exists():
            continue
        qc = Counter()
        articles = news(base / "news.tsv", qc, threshold)
        for i, a in articles.items():
            if catalog.setdefault(i, a) != a:
                qc["metadata_change_ignored"] += 1
        src = base / "behaviors.tsv"
        schema = pa.schema(
            [
                ("seq", pa.int64()),
                ("id", pa.string()),
                ("user", pa.string()),
                ("t", pa.int64()),
                ("history", pa.string()),
                ("shown", pa.string()),
                ("clicks", pa.string()),
            ]
        )
        tmp = out / "ingest.parquet"
        rows = []
        with (
            pq.ParquetWriter(tmp, schema, compression="zstd") as writer,
            src.open(encoding="utf-8-sig") as f,
        ):
            for line_no, line in enumerate(f):
                try:
                    q = parse(line, part, qc)
                except ValueError:
                    qc["bad_request"] += 1
                    continue
                if q.clicks is not None:
                    qc["clicked_pairs_before_dedup"] += len(q.clicks)
                    qc["multiclick_rows"] += int(len(q.clicks) > 1)
                    qc["no_click_rows"] += int(not q.clicks)
                qc["missing_history_metadata"] += sum(i not in catalog for i in q.history)
                qc["missing_metadata"] += sum(i not in catalog for i in q.shown)
                rows.append(
                    dict(
                        seq=line_no,
                        id=q.id,
                        user=q.user,
                        t=q.t,
                        history=" ".join(q.history),
                        shown=" ".join(q.shown),
                        clicks=None if q.clicks is None else " ".join(sorted(q.clicks)),
                    )
                )
                if len(rows) == 8192:
                    writer.write_table(pa.Table.from_pylist(rows, schema))
                    rows.clear()
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema))
        db.read_parquet(str(tmp)).create_view("raw", replace=True)
        dest = out / (part + ".parquet")
        db.sql(
            "select * exclude(seq) from raw qualify row_number() over(partition by id order by seq)=1 order by t,id"
        ).write_parquet(str(dest), compression="zstd")
        n, lo, hi, nlab = (
            db.read_parquet(str(dest)).aggregate("count(*),min(t),max(t),count(clicks)").fetchone()
        )
        if not n:
            raise ValueError(f"{part} has no valid requests")
        qc["duplicate_request"] = db.sql("select count(*) from raw").fetchone()[0] - n
        report[part] = dict(
            quality=qc,
            requests=n,
            labeled=nlab,
            articles=len(articles),
            start=lo,
            end=hi,
            dates=[str(EPOCH + timedelta(seconds=x)) for x in (lo, hi)],
            news_hash=sha(base / "news.tsv"),
            behavior_hash=sha(src),
            parquet_hash=sha(dest),
        )
        db.execute("DROP VIEW raw")
        tmp.unlink()
    db.close()
    dump(out / "quality.json", report)
    return report


def windows(report: dict, cuts: list) -> dict:
    a, b = report["train"], report["dev"]
    if any(p["labeled"] != p["requests"] for p in (a, b)):
        raise ValueError("train/dev require labels")
    lo, hi = a["start"], a["end"] + 1
    if hi > b["start"]:
        raise ValueError("train overlaps dev, inspect source timestamps")
    val, d1, d2 = [
        int((datetime.fromisoformat(x) - EPOCH).total_seconds())
        if isinstance(x, str)
        else lo + int(x * (hi - lo))
        for x in cuts
    ]
    if not lo < val < d1 < d2 < hi:
        raise ValueError("invalid D0 fit / validation / D1 / D2 cuts")
    return dict(
        fit=(lo, val),
        valid=(val, d1),
        D0=(lo, d1),
        D1=(d1, d2),
        D2=(d2, b["start"]),
        D3=(b["start"], b["end"] + 1),
    )


def requests(out: Path, bounds: tuple, part="train", limit=50):
    lo, hi = bounds
    file = pq.ParquetFile(out / (part + ".parquet"))
    for j in range(file.num_row_groups):
        stats = file.metadata.row_group(j).column(2).statistics
        if stats and (stats.max < lo or stats.min >= hi):
            continue
        for block in file.iter_batches(batch_size=4096, row_groups=[j]):
            for q in block.to_pylist():
                if lo <= q["t"] < hi:
                    yield Request(
                        q["id"],
                        q["user"],
                        q["t"],
                        tuple(q["history"].split()[-limit:]) if limit else (),
                        tuple(q["shown"].split()),
                        None if q["clicks"] is None else frozenset(q["clicks"].split()),
                    )


def seconds(it):
    for t, group in groupby(it, key=lambda q: q.t):
        yield t, list(group)


def synthetic(root: Path, seed=91):
    """Uniform samples without relevance assumptions. Paired requests share a clock tick."""
    rng = random.Random(seed)
    articles = []
    for j in range(560):
        entity = json.dumps(
            [dict(WikidataId=f"Q{j % 17}", Label=f"club {j % 17}", Confidence=0.91)]
        )
        articles.append(
            "\t".join(
                [
                    f"N{j}",
                    f"topic{j % 7}",
                    f"local{j % 4}",
                    f"City {j % 29} update number {j}",
                    "" if j % 3 == 0 else f"Report from district {j % 23}",
                    "",
                    entity if j % 5 else "",
                    "[]",
                ]
            )
        )
    for part, start, end in [("train", 0, 100), ("dev", 100, 116)]:
        base = root / part
        base.mkdir(parents=True, exist_ok=True)
        if (base / "news.tsv").exists() or (base / "behaviors.tsv").exists():
            raise FileExistsError(base)
        (base / "news.tsv").write_text(
            "\n".join(articles[: 500 if part == "train" else 560]), encoding="utf8"
        )
        with (base / "behaviors.tsv").open("w", encoding="utf8") as file:
            for j in range(start, end):
                t = datetime(2019, 11, 9) + timedelta(hours=j // 2)
                for b in range(2):
                    u = rng.randrange(24)
                    h = (
                        " ".join(f"N{x}" for x in rng.sample(range(280), rng.randrange(8)))
                        if j % 8
                        else ""
                    )
                    n = 360 if j < 60 else 500 if j < 100 else 560
                    ids = rng.sample(range(1, n), 23)
                    if j in [0, 2, 58, 100]:
                        ids.append(0)
                    positives = set(rng.sample(ids, 1 + int(j % 3 == 0)))
                    items = " ".join(f"N{x}-{int(x in positives)}" for x in ids)
                    file.write(f"{2 * j + b}\tU{u}\t{t.strftime(FMT)}\t{h}\t{items}\n")
