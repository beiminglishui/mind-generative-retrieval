"""D0 training, chronological validation, version-guarded epoch recovery."""

import logging
from pathlib import Path

import numpy as np
import torch

from .generation import Predictor
from .nrms import NRMS
from .quantization import RQVAE, Vocabulary
from .utils import batches, dump, seed


def fit(model, loss, stream, config: dict, folder: Path, name: str, version: str):
    device = config["device"]
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    cuda = device.startswith("cuda")
    amp = config["amp"] and cuda
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best = float("inf")
    wait = start = 0
    log = []
    last = folder / (name + ".last.pt")
    checkpoint = folder / (name + ".pt")

    def save(path, obj):
        tmp = path.with_suffix(".tmp")
        torch.save(obj, tmp)
        tmp.replace(path)

    if last.exists():
        state = torch.load(last, map_location=device, weights_only=True)
        if state["version"] != version:
            raise ValueError("checkpoint mismatch, choose a fresh run")
        model.load_state_dict(state["net"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        best, wait, start, log = state["progress"]
    for epoch in range(start, config["epochs"]):
        if wait >= config["patience"]:
            break
        seed(config["seed"] + epoch)
        record = dict(epoch=epoch, parameters=sum(p.numel() for p in model.parameters()))
        for mode in ("fit", "valid"):
            train = mode == "fit"
            model.train(train)
            total = count = 0
            aux = {}
            with torch.set_grad_enabled(train):
                for block in batches(stream(mode), config["batch"]):
                    with torch.autocast("cuda", enabled=amp):
                        value = loss(block)
                    if value is None:
                        continue
                    if isinstance(value, tuple):
                        value, parts = value
                        for key, x in parts.items():
                            aux[key] = aux.get(key, 0) + float(x.detach()) * len(block)
                    if not torch.isfinite(value):
                        raise FloatingPointError(name)
                    if train:
                        opt.zero_grad(set_to_none=True)
                        scaler.scale(value).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()
                    total += float(value.detach()) * len(block)
                    count += len(block)
            if not count:
                raise ValueError(f"{name}: empty {mode} supervision")
            record[mode] = total / count
            record[mode + "_terms"] = {k: v / count for k, v in aux.items()}
        log.append(record)
        logging.info("%s %s", name, record)
        wait += 1
        if record["valid"] < best:
            best = record["valid"]
            wait = 0
            save(checkpoint, dict(net=model.state_dict(), version=version))
        save(
            last,
            dict(
                net=model.state_dict(),
                optimizer=opt.state_dict(),
                scaler=scaler.state_dict(),
                version=version,
                progress=(best, wait, epoch + 1, log),
            ),
        )
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    if saved["version"] != version:
        raise ValueError(name)
    model.load_state_dict(saved["net"])
    dump(folder / (name + ".json"), log)
    return model.eval().requires_grad_(False)


def upstream(c, folder, version, stream, articles, vectors, fit_ids, val_ids, lex_ids):
    seed(c["seed"])
    vocab = Vocabulary(c["books"])
    rq = RQVAE(c["encoder"]["dim"], c["latent"], c["books"], c["update"]).to(c["device"])

    def tensor(ids):
        return torch.from_numpy(np.stack([vectors[i] for i in ids])).to(c["device"])

    ids = sorted(fit_ids)
    init = np.random.default_rng(c["seed"]).choice(ids, min(len(ids), 16384), replace=False)
    with torch.no_grad():
        rq.rq.initialize(rq.encoder(tensor(init)))

    def rq_loss(block):
        _, parts = rq(tensor(block))
        return parts["reconstruction"] + parts["codebook"] + c["commit"] * parts[
            "commitment"
        ], parts

    fit(rq, rq_loss, lambda m: ids if m == "fit" else sorted(val_ids), c, folder, "rq", version)
    semantic = {}
    for keys in batches(sorted(vectors), c["batch"]):
        semantic.update(zip(keys, map(vocab.tokens, rq.quantize(tensor(keys)).tolist())))
    seed(c["seed"])
    nrms = NRMS(articles, lex_ids, c["width"])
    dump(folder / "lexicon.json", nrms.lex)
    fit(nrms, nrms.loss, stream, c, folder, "nrms", version)
    return vocab, rq, semantic, nrms


def train_head(c, folder, version, stream, vocab, paths, name, ar):
    seed(c["seed"])
    model = Predictor(vocab, c["width"], c["layers"], ar)
    return fit(model, lambda rows: model.loss(rows, paths), stream, c, folder, name, version)
