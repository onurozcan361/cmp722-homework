"""Runs every supervised experiment. Finished runs are skipped, so it can be interrupted freely.

  tune  : lr grid per (init, fraction), validation only, separate seed
  final : best lr from `tune`, 3 seeds, test evaluated once per run
"""
import argparse
import json

import torch

import config as C
import data
import finetune
import utils


def tag(init, frac, *rest):
    return "_".join([init, f"{int(frac * 100)}pct", *rest])


def tune(train_val, device, cfg_kw):
    for init in C.FINETUNE_INITS:
        for frac in C.FRACTIONS:
            for lr in C.LR_GRID:
                path = C.OUT_DIR / "tune" / f"{tag(init, frac, f'lr{lr}')}.json"
                if path.exists():
                    continue
                cfg = C.FinetuneConfig(init=init, fraction=frac, seed=C.TUNE_SEED, lr=lr, **cfg_kw)
                res = finetune.train(cfg, train_val, device)
                utils.write_json(path, res)
                print(f"[tune] {path.stem}: val {res['val_acc']:.4f} ({res['seconds']}s)", flush=True)


def best_lr(init, frac):
    runs = [json.loads((C.OUT_DIR / "tune" / f"{tag(init, frac, f'lr{lr}')}.json").read_text())
            for lr in C.LR_GRID]
    return max(runs, key=lambda r: r["val_acc"])["cfg"]["lr"]


def final(train_val, test, device, cfg_kw):
    for frac in C.FRACTIONS:
        for seed in C.SEEDS:
            for init in C.FINETUNE_INITS:
                path = C.OUT_DIR / "final" / f"{tag(init, frac, 'finetune', f's{seed}')}.json"
                if path.exists():
                    continue
                cfg = C.FinetuneConfig(init=init, fraction=frac, seed=seed, lr=best_lr(init, frac), **cfg_kw)
                keep = C.OUT_DIR / "models" / f"{tag(init, frac)}.pt" if (frac == 1.0 and seed == 0) else None
                res = finetune.train(cfg, train_val, device, test, keep)
                utils.write_json(path, res)
                print(f"[final] {path.stem}: lr {cfg.lr} test {res['test']['acc']:.4f}", flush=True)
            for init in C.PROBE_INITS:
                path = C.OUT_DIR / "final" / f"{tag(init, frac, 'probe', f's{seed}')}.json"
                if path.exists():
                    continue
                res = finetune.linear_probe(init, frac, seed, train_val, device, test)
                utils.write_json(path, res)
                print(f"[final] {path.stem}: test {res['test']['acc']:.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tune", "final"])
    ap.add_argument("--smoke", action="store_true", help="20 steps; validation stands in for test")
    args = ap.parse_args()
    dev = torch.device("cuda")
    kw = {"steps": 20, "eval_every": 10} if args.smoke else {}
    tv = data.load_train_val()
    if args.stage == "tune":
        tune(tv, dev, kw)
    else:
        final(tv, tv[1] if args.smoke else data.load_test(), dev, kw)
