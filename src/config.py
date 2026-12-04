"""Paths and hyper-parameters shared by every script."""
import os
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("STL10_ROOT", "/mnt/ssd_1_8/cmp722_dataset")) / "stl10_binary"
OUT_DIR = Path(os.environ.get("CMP722_OUT", PROJECT / "outputs"))

CLASSES = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]
NUM_CLASSES = 10

# ImageNet statistics are used for every method so that the input pipeline is identical.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

VAL_PER_CLASS = 50      # held out of the official 5k train split, fixed for all experiments
SPLIT_SEED = 0
FRACTIONS = (0.1, 1.0)
SEEDS = (0, 1, 2)
TUNE_SEED = 100
FINETUNE_INITS = ("scratch", "simclr", "imagenet")
PROBE_INITS = ("simclr", "imagenet")
LR_GRID = (0.1, 0.03, 0.01, 0.003)   # the same grid for every initialisation
C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)


@dataclass
class SimCLRConfig:
    epochs: int = 200
    batch_size: int = 512
    lr: float = 0.24
    weight_decay: float = 5e-4
    momentum: float = 0.9
    warmup_epochs: int = 10
    temperature: float = 0.5
    proj_hidden: int = 512
    proj_dim: int = 128
    knn_every: int = 10
    seed: int = 0
    max_images: int = 0             # 0 = all 100k unlabeled images

    def dict(self):
        return asdict(self)


@dataclass
class FinetuneConfig:
    init: str = "scratch"           # scratch | simclr | imagenet
    fraction: float = 1.0
    seed: int = 0
    lr: float = 0.03
    steps: int = 5000               # equal step budget for every method and label fraction
    batch_size: int = 128
    weight_decay: float = 5e-4
    momentum: float = 0.9
    warmup_frac: float = 0.05
    eval_every: int = 250

    def dict(self):
        return asdict(self)
