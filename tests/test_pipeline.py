import json

import pyarrow.parquet as pq
import pytest

from mind_retrieval.data import synthetic
from mind_retrieval.pipeline import run


@pytest.fixture(scope="module")
def paired(tmp_path_factory):
    root = tmp_path_factory.mktemp("paired")
    c = json.loads(open("configs/demo.json").read())
    c.update(epochs=1, measure=2, warmup=1, bootstrap=10)
    synthetic(root)
    a = run(root, root / "one", c, synthetic=True)
    # Change first dev labels, second tick exposure and future-only metadata.
    path = root / "dev/behaviors.tsv"
    rows = path.read_text().splitlines()
    row = rows[0].split("\t")
    row[-1] = " ".join(i[:-1] + str(1 - int(i[-1])) for i in row[-1].split())
    rows[0] = "\t".join(row)
    rows[4] = rows[4].rsplit("\t", 1)[0] + "\tN999-1 N501-0"
    path.write_text("\n".join(rows))
    with (root / "dev/news.tsv").open("a") as f:
        f.write("\nN999\tnew\tcat\tfuture article\t\t\t[]\t[]")
    b = run(root, root / "two", c, synthetic=True)
    return root, a, b


def test_end_to_end(paired):
    root, r, _ = paired
    assert r["synthetic"] and r["counts"]["requests"] == 32
    assert set(r["benchmark"]["rows"]) == {5, 10, 20, 50}
    assert len(r["effects"]) == 7 and "perm_41_ar" in r["groups"]
    assert len(r["cross_ranker_recall"]) == 8
    assert r["counts"]["targets"] > 0 and r["counts"]["targets"] < r["counts"]["clicks"]
    assert r["groups"]["B+ANN+G"]["micro"] - r["groups"]["B+ANN"]["micro"] == pytest.approx(
        r["gain"]
    )
    for name in (
        "rq.pt",
        "semantic_ar.pt",
        "nrms.pt",
        "random_flat.pt",
        "original.10.txt",
        "extended.50.txt",
        "targets.parquet",
    ):
        assert (root / "one" / name).stat().st_size > 0


def test_future_and_current_perturbation(paired):
    root, _, _ = paired

    def first(folder):
        rows = pq.read_table(root / folder / "targets.parquet").to_pylist()
        return [json.loads(r["payload"]) for r in rows if r["second"] == rows[0]["second"]]

    a, b = first("one"), first("two")
    assert a[0]["targets"] != b[0]["targets"]
    assert len(a) == len(b) == 4
    for x, y in zip(a, b):
        for field in ("history", "channels", "rrf", "ranked", "beam"):
            assert x[field] == y[field]
    assert (root / "one/locked.json").read_bytes() == (root / "two/locked.json").read_bytes()


def test_resume_is_identical(paired):
    root, _, expected = paired
    folder = root / "two"
    config = json.loads((folder / "manifest.json").read_text(encoding="utf8"))["config"]
    before = pq.read_table(folder / "targets.parquet")
    resumed = run(root, folder, config, synthetic=True)
    assert resumed["groups"] == expected["groups"]
    assert before.equals(pq.read_table(folder / "targets.parquet"))
