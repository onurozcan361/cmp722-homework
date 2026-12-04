"""STL-10 binary loading. Images are kept as uint8 tensors on the training device,
so there are no data-loader workers and no CPU bottleneck."""
import numpy as np
import torch

import config as C


def _images(name, limit=0):
    raw = np.memmap(C.DATA_DIR / name, dtype=np.uint8, mode="r").reshape(-1, 3, 96, 96)
    if limit:
        raw = raw[:limit]
    # files are column-major: (N, C, W, H) -> (N, C, H, W)
    return torch.from_numpy(np.ascontiguousarray(raw.transpose(0, 1, 3, 2)))


def _labels(name):
    return torch.from_numpy(np.fromfile(C.DATA_DIR / name, dtype=np.uint8).astype(np.int64) - 1)


def load_unlabeled(limit=0):
    return _images("unlabeled_X.bin", limit)


def load_test():
    return _images("test_X.bin"), _labels("test_y.bin")


def load_train_val():
    """Official 5k train split -> 4500 train / 500 val (stratified, fixed)."""
    x, y = _images("train_X.bin"), _labels("train_y.bin")
    rng = np.random.default_rng(C.SPLIT_SEED)
    train, val = [], []
    for c in range(C.NUM_CLASSES):
        idx = rng.permutation(np.flatnonzero(y.numpy() == c))
        val.extend(idx[:C.VAL_PER_CLASS])
        train.extend(idx[C.VAL_PER_CLASS:])
    train, val = torch.tensor(sorted(train)), torch.tensor(sorted(val))
    return (x[train], y[train]), (x[val], y[val])


def label_subset(y, fraction, seed):
    """Class-balanced subset of the train pool; the same seed gives every method the same images."""
    if fraction >= 1.0:
        return torch.arange(len(y))
    rng = np.random.default_rng(1000 + seed)
    keep = []
    for c in range(C.NUM_CLASSES):
        idx = np.flatnonzero(y.numpy() == c)
        keep.extend(rng.permutation(idx)[: max(1, round(fraction * len(idx)))])
    return torch.tensor(sorted(keep))


def batches(n, batch_size, generator, device):
    """Endless stream of shuffled index batches (drops the incomplete tail of each epoch)."""
    batch_size = min(batch_size, n)
    while True:
        perm = torch.randperm(n, generator=generator, device=device)
        for i in range(0, n - batch_size + 1, batch_size):
            yield perm[i:i + batch_size]
