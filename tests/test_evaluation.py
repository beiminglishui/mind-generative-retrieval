from collections import Counter

import pytest

from mind_retrieval.benchmark import frontier, retention
from mind_retrieval.evaluation import (
    Evaluation,
    bootstrap,
    decompose,
    effects,
    funnel,
    official,
    routing,
)


def ranks(s):
    return {300: s, 50: s[:2], 10: s[:1]}


@pytest.fixture
def report():
    ev = Evaluation()
    for u, y, t, a, b in [
        ("u", "abc", "abc", "ab", "bc"),
        ("u", "dx", "d", "", "d"),
        ("v", "z", "", "", ""),
    ]:
        e = set(t) & set("ab")
        ev.add(
            u,
            set(y),
            set(t),
            ranks(a),
            ranks(b),
            {"p": a, "f": b},
            {"seen": e, "unseen": set(t) - e},
            set(t),
            set(b),
        )
    return ev.report()


def test_multiclick(report):
    assert report["counts"]["added"] == 2 and report["counts"]["lost"] == 1
    assert report["counts"]["common"] == 1 and report["reach"] == 4 / 6


def test_denominators(report):
    f = report["groups"]["f"]
    assert f["micro"] == 0.75 and f["macro"] == pytest.approx(5 / 6) and f["all_clicks"] == 0.5


def test_net(report):
    assert report["gain"] == report["added_rate"] - report["loss_rate"] == 0.25


def test_slice_accounting(report):
    s = report["slices"]
    assert s["seen"]["contribution"] + s["unseen"]["contribution"] == report["gain"]
    assert s["seen"]["unstable"] and s["unseen"]["fraction"] == 2


def test_empty_denominators():
    r = Evaluation().report()
    assert r["gain"] is None and r["slices"]["seen"]["fraction"] is None


def test_effects():
    r = effects(1, 2, 3, 6)
    assert r == dict(
        semantic=3,
        autoregression=2,
        interaction=2,
        ar_random=1,
        ar_semantic=3,
        semantic_flat=2,
        semantic_ar=4,
    )


def test_paired_resampling():
    data = {
        "u": dict(all=3, all_delta=1, beam_5=0, beam_10=3),
        "v": dict(all=1, all_delta=-1, beam_5=0, beam_10=1),
    }
    out = bootstrap(data, 200, 5)
    assert out["all"]["ci95"] == [-1, 1 / 3] and out == bootstrap(data, 200, 5)
    assert out["beam_10-beam_5"]["ci95"] == [1.0, 1.0]


def test_decomposition():
    p = {300: "abc", 50: "ab", 10: "a"}
    f = {300: "bcd", 50: "cd", 10: "c"}
    assert decompose(set("abcd"), p, f, 50) == (1, 1, 0)
    assert decompose(set("abcd"), p, f, 10) == (0, 1, 1)


def test_trace_intersection():
    out = funnel(set("abcde"), ranks("a"), ranks("ebc"), set("bcd"), set("be"))
    assert out == [set("bcde"), set("bcd"), {"b"}, {"b"}, {"b"}, set()]


def test_beam_retention_and_frontier():
    assert retention(0.6, 0.7, 0.5) == pytest.approx(0.5)
    assert retention(0.6, 0.5, 0.5) is None
    assert frontier({5: (1, 2), 10: (2, 3), 20: (3, 2)}) == [5, 10]


def test_route():
    assert routing(Counter({1: 1, 0: 2, -1: 1}), 0.25) == 1
    assert routing(Counter({1: 1, 0: 2, -1: 1}), 1) == 0


def test_official():
    r = official(dict(a=3, b=2, c=1), {"a", "c"})
    assert r["auc"] == 0.5 and r["mrr"] == pytest.approx(2 / 3)
