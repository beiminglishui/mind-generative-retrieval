import json
from pathlib import Path

import faiss
import numpy as np
import pytest
import torch

from mind_retrieval.data import Article, Request
from mind_retrieval.indexing import Pool

torch.set_num_threads(1)
faiss.omp_set_num_threads(1)


@pytest.fixture
def cfg():
    return json.loads(Path("configs/demo.json").read_text())


def request(t=0, shown="ab", clicked="a", history="b"):
    return Request(str(t), "u", t, tuple(history), tuple(shown), frozenset(clicked))


@pytest.fixture
def pool(cfg):
    a = {i: Article(i, "x", "story " + i, "", (), ()) for i in "abc"}
    v = dict(zip(a, np.eye(3, dtype=np.float32)))
    p = {"semantic": dict(a=(4, 6, 8), b=(4, 6, 8), c=(5, 7, 8))}
    return Pool(a, p, v, v, cfg)
