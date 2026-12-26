import numpy as np
import pytest
import torch
from conftest import request
from transformers import BertConfig, BertModel, BertTokenizerFast

from mind_retrieval.encoding import Encoder
from mind_retrieval.fusion import FIVE
from mind_retrieval.generation import Predictor
from mind_retrieval.pipeline import run
from mind_retrieval.quantization import Vocabulary
from mind_retrieval.ranking import Samples
from mind_retrieval.retrieval import profile


def test_exposed_only(pool, tmp_path, cfg):
    pool.begin(0)
    pool.end([request(0, "abc")])
    pool.begin(1)
    samples = Samples(tmp_path, "rank", False)
    samples.collect(request(1), "acb", {n: "abc" for n in FIVE}, {}, profile("b", pool), pool, cfg)
    samples.file.close()
    samples.target.close()
    assert samples.groups == [2]
    assert np.fromfile(samples.labels, dtype=np.float32).tolist() == [1, 0]


@pytest.mark.parametrize("backend", ["e5", "bge"])
def test_local_frozen_encoder(backend, tmp_path):
    folder = tmp_path / "encoder"
    folder.mkdir()
    vocab = folder / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nnews\ncity\n")
    BertTokenizerFast(vocab_file=str(vocab)).save_pretrained(folder)
    BertModel(
        BertConfig(
            vocab_size=7,
            hidden_size=16,
            num_attention_heads=2,
            num_hidden_layers=1,
            intermediate_size=32,
        )
    ).save_pretrained(folder)
    config = dict(backend=backend, path=str(folder), dim=16, length=32)
    encoder = Encoder(config, tmp_path / "db", "cpu")
    x = encoder.encode(["news", "city news"])
    assert x.shape == (2, 16)
    np.testing.assert_allclose(np.linalg.norm(x, axis=-1), 1, rtol=1e-5)
    assert not any(p.requires_grad for p in encoder.model.parameters())
    encoder.db.close()


@pytest.mark.parametrize("width,layers,sizes", [(24, 1, [4] * 3), (128, 2, [32, 16, 8])])
def test_matched_capacity(width, layers, sizes):
    v = Vocabulary(sizes)
    budgets = [
        sum(p.numel() for p in Predictor(v, width, layers, ar).parameters()) for ar in [True, False]
    ]
    assert abs(budgets[0] / budgets[1] - 1) < 0.05


def test_selection_scope(tmp_path, cfg):
    with pytest.raises(ValueError, match="D2"):
        run(tmp_path, tmp_path, dict(cfg, grid=[dict(depth=3)]))


def test_request_loss():
    v = Vocabulary([2] * 3)
    m = Predictor(v, 16, 1).eval()
    p = dict(a=v.paths[0], b=v.paths[0], c=v.paths[-1])
    single = [m.loss([request(0, "abc", i)], p) for i in "ac"]
    mixed = m.loss([request(0, "abc", "abc"), request(0, "abc", "c")], p)
    torch.testing.assert_close(mixed, (single[0] + 2 * single[1]) / 3)


def test_matched_depth(cfg):
    from mind_retrieval.fusion import matched

    cfg = dict(cfg, depth=2, wide=4)
    channels = {key: list("abcd") for key in FIVE}
    expanded, missing = matched(dict(channels, g=["e", "f"]), set("abcdef"), cfg)
    assert missing == 0 and list(expanded) == list("abc")
    assert expanded["c"] == pytest.approx(2 / 63)
    _, missing = matched({key: list("ab") for key in (*FIVE, "g")}, set("ab"), cfg)
    assert missing == 2
