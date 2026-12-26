"""Frozen, content-addressed vectors. No corpus statistics in either encoder."""

import re
import sqlite3
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import HashingVectorizer

from .utils import batches, digest, sha


def terms(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class Encoder:
    def __init__(self, config: dict, cache: Path, device: str):
        self.c = config
        self.device = device
        self.hits = self.misses = 0
        self.db = sqlite3.connect(cache)
        self.db.execute("create table if not exists vectors(key text primary key,v blob)")
        self.dim = config["dim"]
        files = {}
        if config["backend"] == "hash":
            self.model = HashingVectorizer(
                n_features=self.dim, ngram_range=(1, 2), dtype=np.float32
            )
        else:
            from transformers import AutoModel, AutoTokenizer

            folder = Path(config["path"])
            if config["backend"] not in ("bge", "e5") or not folder.is_dir():
                raise ValueError("supply local BGE/E5 directory")
            files = {
                str(p.relative_to(folder)): sha(p) for p in sorted(folder.rglob("*")) if p.is_file()
            }
            self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
            self.model = (
                AutoModel.from_pretrained(folder, local_files_only=True)
                .to(device)
                .eval()
                .requires_grad_(False)
            )
            if self.model.config.hidden_size != self.dim:
                raise ValueError("encoder width mismatch")
        self.version = digest(
            [
                config,
                files,
                "template-v1",
                sha(Path(__file__)),
                [version(pkg) for pkg in ("torch", "transformers", "scikit-learn", "tokenizers")],
            ]
        )

    @torch.inference_mode()
    def encode(self, texts: list[str]) -> np.ndarray:
        if self.c["backend"] == "hash":
            return self.model.transform(texts).toarray()
        if self.c["backend"] == "e5":
            texts = ["passage: " + x for x in texts]
        x = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.c["length"], return_tensors="pt"
        ).to(self.device)
        hidden = self.model(**x).last_hidden_state
        mask = x.attention_mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1) if self.c["backend"] == "e5" else hidden[:, 0]
        return torch.nn.functional.normalize(pooled.float()).cpu().numpy()

    def vectors(self, articles: dict, ids, batch: int) -> dict:
        out = {}
        for block in batches(sorted(ids), batch):
            todo = {}
            for i in block:
                text = articles[i].text()
                key = digest([self.version, text])
                row = self.db.execute("select v from vectors where key=?", (key,)).fetchone()
                if row:
                    self.hits += 1
                    out[i] = np.frombuffer(row[0], dtype="float32")
                else:
                    self.misses += 1
                    todo[i] = (key, text)
            if todo:
                for i, v in zip(todo, self.encode([x[1] for x in todo.values()]), strict=True):
                    out[i] = v
                    self.db.execute(
                        "insert or replace into vectors values (?,?)", (todo[i][0], v.tobytes())
                    )
                self.db.commit()
        return out
