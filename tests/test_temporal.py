from collections import Counter
from datetime import timedelta

import pytest
from conftest import request

from mind_retrieval.data import EPOCH, news, parse, requests, scan, synthetic, windows
from mind_retrieval.experiment import target_slices


def test_mind_format():
    qc = Counter()
    q = parse("8\tU8\t11/15/2019 12:02:01 AM\t\tN4-1 N1-0 N2-1 N2-1", "train", qc)
    assert q.clicks == {"N4", "N2"} and q.shown == ("N4", "N1", "N2") and not q.history
    assert (EPOCH + timedelta(seconds=q.t)).hour == 0 and qc["duplicate_item"] == 1


def test_unlabeled_and_limits():
    history = " ".join(map(str, range(55)))
    q = parse(f"8\tU8\t11/15/2019 12:02:01 PM\t{history}\tN4 N3", "test", Counter())
    assert q.clicks is None and q.history == tuple(map(str, range(5, 55)))
    with pytest.raises(ValueError):
        parse("8\tU8\t11/15/2019 12:02:01 PM\t\tN4 N3-1", "dev", Counter())


def test_entities(tmp_path):
    f = tmp_path / "news.tsv"
    row = 'N\tx\ty\tNews\t\turl\tbad\t[{"WikidataId":"Q","Confidence":0.9}]\n'
    f.write_text(row * 2)
    qc = Counter()
    a = news(f, qc)["N"]
    assert a.entities == {"Q"} and qc["invalid_entities"] == 2 and qc["duplicate_news"] == 1


def test_order_dedup_splits(tmp_path, cfg):
    synthetic(tmp_path)
    f = tmp_path / "train/behaviors.tsv"
    rows = f.read_text().splitlines()
    f.write_text("\n".join(rows[::-1] + [rows[0], "corrupt"]))
    stats = scan(tmp_path, tmp_path / "table")
    w = windows(stats, cfg["cuts"])
    parts = [
        list(requests(tmp_path / "table", w[k], "dev" if k == "D3" else "train"))
        for k in ("D0", "D1", "D2", "D3")
    ]
    assert all(a[-1].t < b[0].t for a, b in zip(parts, parts[1:]))
    assert sum(map(len, parts)) == 232 and stats["train"]["quality"]["duplicate_request"] == 1
    stats["dev"]["start"] = stats["train"]["end"]
    with pytest.raises(ValueError):
        windows(stats, cfg["cuts"])


def test_same_second(pool):
    q = [request(0, "a"), request(0, "b", "b")]
    snap = pool.begin(0)
    assert all((pool.version, pool.now) == snap and not pool.active for _ in q)
    pool.end(q)
    with pytest.raises(ValueError):
        pool.begin(0)
    pool.begin(1)
    assert pool.active == {"a", "b"} and pool.clicks["b"] == 1


@pytest.mark.parametrize("hours", [6, 24, 48, 0])
def test_left_endpoint_and_reactivation(pool, hours):
    pool.window = 3600 * hours
    pool.begin(0)
    pool.end([request()])
    end = pool.window or 1000000
    pool.begin(end)
    assert pool.active == {"a", "b"}
    pool.end([])
    pool.begin(end + 1)
    assert ("a" in pool.active) == (hours == 0)
    assert pool.reason("c") == "first" and pool.reason("z") == "missing"
    pool.end([request(end + 1, "a")])
    pool.begin(end + 2)
    assert "a" in pool.active and pool.first["a"] == 0 and pool.last["a"] == end + 1


def test_refresh_versions(pool):
    pool.begin(0)
    pool.end([request()])
    pool.begin(10)
    pool.end([request(10, "a")])
    pool.begin(86401)
    assert pool.active == {"a"} and pool.reason("b") == "expired"
    assert pool.tries["semantic"].counts[()] == 1
    assert "b" not in pool.bm.postings and "a" in pool.bm.postings


def test_independent_unseen(pool):
    pool.begin(0)
    pool.end([request()])
    pool.begin(1)
    r = target_slices({"a", "b"}, pool, {"a"}, {"a", "b"}, set())
    assert r["unseen"] == r["zero_click"] == {"b"} and not r["system_unseen"]
    assert r["age_0_1"] == {"a", "b"}


def test_snapshot(pool, tmp_path, cfg):
    pool.begin(0)
    pool.end([request()])
    pool.snapshot(tmp_path / "s", "ok")
    other = type(pool)(pool.articles, pool.paths, pool.ann.vectors, pool.nr.vectors, cfg)
    with pytest.raises(ValueError):
        other.restore(tmp_path / "s", "bad")
    other.restore(tmp_path / "s", "ok")
    for p in (pool, other):
        p.begin(1)
        assert p.active == {"a", "b"} and list(p.popular(2)) == ["a", "b"]
        p.end([])
        p.begin(86401)
        assert not p.active
