"""Supervised training of ResNet-18 from a given initialisation, plus the linear probe.
The test split is only touched when `test` data is passed in (final stage)."""
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import augment
import config as C
import data
import models
import utils


def metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    labels = list(range(C.NUM_CLASSES))
    return {"acc": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
            "per_class_f1": f1_score(y, pred, average=None, labels=labels, zero_division=0).tolist(),
            "confusion": confusion_matrix(y, pred, labels=labels).tolist()}


def train(cfg, train_val, device, test=None, save_to=None):
    (xtr, ytr), (xva, yva) = train_val
    utils.seed_all(cfg.seed)
    torch.backends.cudnn.benchmark = True
    sub = data.label_subset(ytr, cfg.fraction, cfg.seed)
    x, y = xtr[sub].to(device), ytr[sub].to(device)

    model = models.Classifier(cfg.init).to(device, memory_format=torch.channels_last)
    opt = torch.optim.SGD(utils.param_groups(model, cfg.weight_decay), lr=cfg.lr,
                          momentum=cfg.momentum, nesterov=True)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    stream = data.batches(len(x), cfg.batch_size, gen, device)
    warmup = int(cfg.warmup_frac * cfg.steps)
    best = {"val_acc": -1.0, "step": 0, "state": None}
    curve, t0 = [], time.time()
    model.train()
    for step in range(cfg.steps):
        lr = cfg.lr * utils.cosine_warmup(step, cfg.steps, warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        idx = next(stream)
        xb = augment.train_view(x[idx]).to(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = F.cross_entropy(model(xb).float(), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
            pred = models.extract(model, xva, device).argmax(1)
            acc = (pred == yva).float().mean().item()
            curve.append({"step": step + 1, "loss": loss.item(), "val_acc": acc})
            if acc > best["val_acc"]:
                best = {"val_acc": acc, "step": step + 1, "state": copy.deepcopy(model.state_dict())}
    res = {"cfg": cfg.dict(), "n_train": len(x), "val_acc": best["val_acc"], "best_step": best["step"],
           "curve": curve, "seconds": round(time.time() - t0, 1)}
    if test is not None:
        model.load_state_dict(best["state"])
        res["test"] = metrics(test[1], models.extract(model, test[0], device).argmax(1))
        if save_to is not None:
            utils.save_torch(save_to, {k: v.cpu() for k, v in best["state"].items()})
    return res


def linear_probe(init, fraction, seed, train_val, device, test=None):
    """Logistic regression on frozen, un-augmented features; C is chosen on validation."""
    (xtr, ytr), (xva, yva) = train_val
    sub = data.label_subset(ytr, fraction, seed)
    net = models.backbone(init).to(device)
    ftr = models.extract(net, xtr[sub], device).numpy()
    fva = models.extract(net, xva, device).numpy()
    best = None
    for c in C.C_GRID:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))
        clf.fit(ftr, ytr[sub].numpy())
        acc = float(accuracy_score(yva.numpy(), clf.predict(fva)))
        if best is None or acc > best[0]:
            best = (acc, c, clf)
    res = {"cfg": {"init": init, "fraction": fraction, "seed": seed, "C": best[1]},
           "n_train": len(sub), "val_acc": best[0]}
    if test is not None:
        res["test"] = metrics(test[1], best[2].predict(models.extract(net, test[0], device).numpy()))
    return res
