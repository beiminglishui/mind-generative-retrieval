import numpy as np
import pytest
import torch
from conftest import request

from mind_retrieval.encoding import Encoder
from mind_retrieval.fusion import rrf
from mind_retrieval.generation import Predictor, beam_search, history, targets
from mind_retrieval.indexing import Trie, VectorIndex
from mind_retrieval.nrms import NRMS
from mind_retrieval.quantization import RQVAE, Residual, Vocabulary, assignment
from mind_retrieval.retrieval import profile, select
from mind_retrieval.training import fit


def test_residual():
    layer = Residual(1, [2, 2, 2])
    with torch.no_grad():
        for b, n in zip(layer.books, [4.0, 2.0, 1.0]):
            b.weight.copy_(torch.tensor([[0.0], [n]]))
    x = torch.tensor([[5.9]], requires_grad=True)
    q, ids, _, _ = layer(x)
    assert ids.tolist() == [[1, 1, 0]] and q.item() == pytest.approx(6)
    q.sum().backward()
    assert x.grad.item() == 1


def test_rq_updates():
    model = RQVAE(8, 4, [4, 3, 2])
    x = torch.rand(12, 8)
    _, losses = model(x)
    sum(losses.values()).backward()
    assert all(b.weight.grad.abs().sum() > 0 for b in model.rq.books)
    assert model.encoder[0].weight.grad.abs().sum() > 0


def test_vocab():
    v = Vocabulary([32, 16, 8])
    assert len(v.paths) == 4096 and all(v.tokens(v.decode(p)) == p for p in v.paths)
    with pytest.raises(ValueError):
        v.decode((4, 4, 4))


def test_target_mass():
    p = dict(a=(4, 6, 8), b=(4, 6, 8), c=(5, 7, 9))
    assert targets("abbc", p) == {p["a"]: 2 / 3, p["c"]: 1 / 3}
    assert history([], p) == [2] and history("az", p) == [4, 6, 8, 1, 3, 1]


def test_trie_new_combination():
    trie = Trie()
    for i, p in enumerate([(4, 6, 8), (5, 7, 9), (4, 7, 9), (4, 7, 9)]):
        trie.insert(p, str(i))
    assert trie.counts[(4,)] == 3 and trie.children[4,] == {6, 7}
    trie.remove((4, 7, 9), "2")
    assert trie.counts[4, 7] == 1
    trie.remove((4, 7, 9), "3")
    assert trie.children[4,] == {6} and (4, 7) not in trie.children


def test_empty_and_tied_beam():
    v = Vocabulary([2] * 3)
    tr = Trie()
    model = Predictor(v, 16, 1).eval()
    assert model.search([[2]], tr, 20) == [[]]
    for i, p in enumerate(reversed(v.paths[:4])):
        tr.insert(p, str(i))

    def step(users, p):
        return torch.zeros(len(users), v.size)

    paths = beam_search(step, 1, v, tr, 20)[0]
    assert [p for p, _ in paths] == v.paths[:4]
    assert len(model.search([[2]], tr, 20, False)[0]) == 8


def test_exhaustive_t5():
    v = Vocabulary([2] * 3)
    tr = Trie()
    model = Predictor(v, 16, 1).eval()
    for i, p in enumerate(v.paths[:-1]):
        tr.insert(p, str(i))
    beams = model.search([[2], [3, 1]], tr, 20)
    with torch.no_grad():
        for h, beam in zip([[2], [3, 1]], beams):
            assert set(dict(beam)) == set(tr.buckets)
            for p, lp in beam:
                y = torch.tensor([p])
                logits = model.model(input_ids=torch.tensor([h]), labels=y).logits
                assert lp == pytest.approx(
                    logits.log_softmax(-1).gather(2, y.unsqueeze(2)).sum().item(), abs=1e-5
                )


def test_full_vocabulary_before_mask():
    v = Vocabulary([2] * 3)
    tr = Trie()
    tr.insert(v.paths[0], "a")
    tr.insert(v.paths[-1], "b")

    def step(users, prefix):
        out = torch.zeros(len(users), v.size)
        for j, p in enumerate(prefix):
            if not p:
                out[j, 4] = 1
            if p == (4,):
                out[j, 0] = 100
        return out

    assert beam_search(step, 1, v, tr, 2)[0][0][0] == v.paths[-1]


def test_bucket_cap(pool, cfg):
    pool.begin(0)
    pool.end([request(0, "abc")])
    pool.begin(1)
    tr = pool.tries["semantic"]
    g, _, stats = select(
        profile("b", pool), [(p, -2.0) for p in tr.buckets], tr, pool, dict(cfg, cap=1, exact=2)
    )
    assert stats["scanned"] == 3 and stats["scored"] == 2 and len(g) == 2


@pytest.mark.parametrize("hnsw", [0, 8])
def test_faiss_lifecycle(hnsw):
    v = dict(zip("abc", np.eye(3, dtype="float32")))
    index = VectorIndex(v, hnsw)
    x = v["a"][None, :]
    for add, drop, first in [("bc", "", "b"), ("a", "", "a"), ("", "a", "b"), ("a", "", "a")]:
        index.update(add, drop)
        assert next(iter(index.search(x, 3)[0])) == first
    assert len(index.ids) == 3


def test_nrms_training(pool):
    m = NRMS(pool.articles, {"a", "b"}, 16)
    loss = m.loss([request(), request(history="")])
    loss.backward()
    assert m.news.attention.in_proj_weight.grad.abs().sum() > 0
    assert m.user.pool[0].weight.grad is not None
    m.eval()
    vec = m.vectors("abc", 2)
    assert not m.users([()], vec).any() and m.users(["ab"], vec).shape == (1, 16)


def test_rrf_ties_and_duplicates():
    out = rrf({"x": "bba", "y": "ab"}, {"x": 1, "y": 1}, {"a", "b"})
    assert list(out) == ["a", "b"] and out["a"] == out["b"]


def test_rrf_zero():
    ch = {"x": "ba", "y": "ca", "g": "dc"}
    first = rrf(ch, {"x": 1, "y": 1}, set("abcd"))
    assert list(first.items()) == list(rrf(ch, {"x": 1, "y": 1, "g": 0}, set("abcd")).items())
    assert "d" not in first


def test_permutation_and_random():
    v = Vocabulary([2] * 3)
    src = {str(j): p for j, p in enumerate(v.paths)} | {"x": v.paths[0]}
    mapped = assignment(src, set(src), v, "permutation", 53)
    assert (
        mapped != src and set(mapped.values()) == set(src.values()) and mapped["x"] == mapped["0"]
    )
    fit = set(src) - {"x"}
    r = assignment(src, fit, v, "random", 42)
    assert sorted(r[k] for k in fit) == sorted(src[k] for k in fit)
    assert r["x"] == assignment(dict(src, z=v.paths[0]), fit, v, "random", 42)["x"]


def test_checkpoint(tmp_path, cfg):
    model = torch.nn.Linear(2, 1)

    def loss(rows):
        return model(torch.ones(len(rows), 2)).square().mean()

    def stream(mode):
        return range(4)

    fit(model, loss, stream, cfg, tmp_path, "tiny", "v")
    w = model.weight.clone()
    model.weight.zero_()
    fit(model, loss, stream, cfg, tmp_path, "tiny", "v")
    assert torch.equal(w, model.weight)
    with pytest.raises(ValueError):
        fit(model, loss, stream, cfg, tmp_path, "tiny", "new")


def test_content_cache(pool, tmp_path, cfg):
    for dim in (64, 128):
        e = Encoder(dict(cfg["encoder"], dim=dim), tmp_path / "cache", "cpu")
        x = e.vectors(pool.articles, "a", 1)["a"]
        assert x.shape == (dim,) and np.linalg.norm(x) == pytest.approx(1)
        e.db.close()
