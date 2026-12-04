"""SimCLR pretraining on the 100k unlabeled STL-10 images (train/test images are not used).
Resumable: re-running continues from the last saved epoch."""
import argparse
import time

import torch

import augment
import config as C
import data
import models
import utils


def main(cfg, device):
    out = C.OUT_DIR / "simclr"
    ckpt_path, hist_path = out / "last.pt", out / "history.json"
    utils.seed_all(cfg.seed)
    torch.backends.cudnn.benchmark = True

    x = data.load_unlabeled(cfg.max_images).to(device)
    (xtr, ytr), (xva, yva) = data.load_train_val()
    model = models.SimCLR(cfg.proj_hidden, cfg.proj_dim).to(device, memory_format=torch.channels_last)
    opt = torch.optim.SGD(utils.param_groups(model, cfg.weight_decay), lr=cfg.lr,
                          momentum=cfg.momentum, nesterov=True)
    steps_per_epoch = len(x) // cfg.batch_size
    total, warmup = cfg.epochs * steps_per_epoch, cfg.warmup_epochs * steps_per_epoch

    start, history = 0, []
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        if ck["cfg"] != cfg.dict():
            raise SystemExit(f"{ckpt_path} was made with another config; move it away to start over")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, history = ck["epoch"], ck["history"]
        print(f"resuming after epoch {start}")

    for epoch in range(start, cfg.epochs):
        t0 = time.time()
        gen = torch.Generator(device=device).manual_seed(cfg.seed * 100003 + epoch)
        stream = data.batches(len(x), cfg.batch_size, gen, device)
        model.train()
        loss_sum = torch.zeros((), device=device)
        for i in range(steps_per_epoch):
            lr = cfg.lr * utils.cosine_warmup(epoch * steps_per_epoch + i, total, warmup)
            for g in opt.param_groups:
                g["lr"] = lr
            xb = x[next(stream)]
            views = torch.cat([augment.simclr_view(xb), augment.simclr_view(xb)])
            views = views.to(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                z = model(views)
            loss = models.nt_xent(*z.chunk(2), cfg.temperature)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.detach()
        rec = {"epoch": epoch + 1, "loss": loss_sum.item() / steps_per_epoch, "lr": lr,
               "seconds": round(time.time() - t0, 1)}
        if not torch.isfinite(loss_sum):
            raise SystemExit(f"non-finite loss at epoch {epoch + 1}")
        last = epoch + 1 == cfg.epochs
        if (epoch + 1) % cfg.knn_every == 0 or last:
            f = lambda im: models.extract(model.backbone, im, device)
            rec["knn_val_acc"] = models.knn_accuracy(f(xtr), ytr, f(xva), yva)
        history.append(rec)
        print(rec, flush=True)
        if (epoch + 1) % cfg.knn_every == 0 or last:
            utils.save_torch(ckpt_path, {"model": model.state_dict(), "opt": opt.state_dict(),
                                         "epoch": epoch + 1, "history": history, "cfg": cfg.dict()})
            utils.write_json(hist_path, {"cfg": cfg.dict(), "history": history})
    utils.save_torch(out / "backbone.pt", model.backbone.state_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="2 short epochs on 2048 images")
    args = ap.parse_args()
    cfg = C.SimCLRConfig()
    if args.smoke:
        cfg = C.SimCLRConfig(epochs=2, warmup_epochs=1, knn_every=1, max_images=2048)
    main(cfg, torch.device("cuda"))
