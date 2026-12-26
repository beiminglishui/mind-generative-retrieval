"""Weighted supervision and batched three-token search."""

from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import T5Config, T5EncoderModel, T5ForConditionalGeneration

from .quantization import Vocabulary


def history(ids, paths: dict) -> list[int]:
    return [x for i in ids for x in (*paths.get(i, (3,)), 1)] or [2]


def targets(clicks, paths: dict) -> dict:
    y = set(clicks)
    counts = Counter(paths[i] for i in sorted(y) if i in paths)
    return {p: n / len(y) for p, n in counts.items()}


class Predictor(nn.Module):
    def __init__(self, vocab: Vocabulary, width: int, layers: int, ar=True):
        super().__init__()
        self.vocab = vocab
        self.ar = ar
        config = T5Config(
            vocab_size=vocab.size,
            d_model=width,
            d_kv=width // 4,
            d_ff=width * 4,
            num_layers=layers,
            num_decoder_layers=layers,
            num_heads=4,
            decoder_start_token_id=0,
            pad_token_id=0,
            eos_token_id=None,
            use_cache=False,
        )
        if not ar:
            # Reinvest decoder budget in the encoder FFN after paying for a dense leaf head.
            extra = 16 * layers * width**2 - len(vocab.paths) * (width + 1)
            config.d_ff = max(width, config.d_ff + round(extra / (2 * layers * width)))
        self.model = T5ForConditionalGeneration(config) if ar else T5EncoderModel(config)
        if not ar:
            self.head = nn.Linear(width, len(vocab.paths))

    def inputs(self, histories):
        x = pad_sequence([torch.tensor(h) for h in histories], batch_first=True).to(
            next(self.parameters()).device
        )
        return x, x.ne(0)

    def flat(self, x, mask):
        z = self.model(input_ids=x, attention_mask=mask).last_hidden_state
        return self.head((z * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True))

    def loss(self, rows, paths):
        examples = [
            (history(q.history, paths), targets(q.clicks, paths))
            for q in rows
            if q.clicks and q.clicks <= paths.keys()
        ]
        if not examples:
            return None
        x, m = self.inputs([h for h, _ in examples])
        js, p, w = zip(*[(j, p, w) for j, (_, d) in enumerate(examples) for p, w in d.items()])
        if self.ar:
            labels = torch.tensor(p, device=x.device)
            logits = self.model(
                input_ids=x[list(js)], attention_mask=m[list(js)], labels=labels
            ).logits
            losses = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none").sum(1)
        else:
            labels = torch.tensor([self.vocab.index[a] for a in p], device=x.device)
            losses = F.cross_entropy(self.flat(x, m)[list(js)], labels, reduction="none")
        return (losses * torch.tensor(w, device=x.device)).sum() / len(examples)

    @torch.inference_mode()
    def search(self, histories: list, trie, width: int, constrained=True) -> list:
        if width < 1:
            raise ValueError(width)
        if constrained and not trie.buckets:
            return [[] for _ in histories]
        x, mask = self.inputs(histories)
        if not self.ar:
            scores = self.flat(x, mask).float().log_softmax(-1).cpu().numpy()
            paths = sorted(trie.buckets) if constrained else self.vocab.paths
            return [
                sorted(
                    ((p, float(row[self.vocab.index[p]])) for p in paths),
                    key=lambda a: (-a[1], a[0]),
                )[:width]
                for row in scores
            ]
        # Cache encoder states once per request. Only three decoder positions.
        z = self.model.encoder(input_ids=x, attention_mask=mask).last_hidden_state

        def step(users, prefix):
            decoder = torch.tensor([(0, *p) for p in prefix], device=x.device)
            return self.model(
                encoder_outputs=(z[users],), attention_mask=mask[users], decoder_input_ids=decoder
            ).logits[:, -1]

        return beam_search(step, len(histories), self.vocab, trie, width, constrained)


def beam_search(step, n: int, vocab: Vocabulary, trie, width: int, constrained=True) -> list:
    beams = [[((), 0.0)] for _ in range(n)]
    for level in vocab.levels:
        flat = [(u, p, s) for u, b in enumerate(beams) for p, s in b]
        if not flat:
            break
        users, ps, _ = zip(*flat)
        logp = step(list(users), ps).float().log_softmax(-1).cpu().numpy()
        beams = [[] for _ in range(n)]
        for (u, p, s), row in zip(flat, logp, strict=True):
            allowed = trie.children.get(p, ()) if constrained else level
            beams[u].extend((p + (c,), s + float(row[c])) for c in allowed)
        beams = [sorted(b, key=lambda a: (-a[1], a[0]))[:width] for b in beams]
    return beams
