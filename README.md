# CMP722: Self-supervised pretraining vs. fine-tuning on STL-10

ResNet-18 at 96x96 under five settings, each with 10% and 100% of the labels and 3 seeds:

| Setting | Initial weights | Training on labels |
|---|---|---|
| Scratch (baseline) | random | full network |
| SimCLR + linear probe | SimCLR on 100k unlabeled images | logistic regression on frozen features |
| SimCLR + fine-tune | same | full network |
| ImageNet + linear probe | torchvision `IMAGENET1K_V1` | logistic regression on frozen features |
| ImageNet + fine-tune | same | full network |

## Results

Test accuracy and macro-F1 on the 8,000-image STL-10 test split, mean ± std over 3 seeds
(from `outputs/results.md`):

| Method | Labels | Accuracy (%) | Macro-F1 (%) |
|---|---|---|---|
| Scratch | 10% | 44.65 ± 2.51 | 44.04 ± 2.62 |
| SimCLR + fine-tune | 10% | 73.52 ± 0.96 | 73.37 ± 0.87 |
| SimCLR + linear probe | 10% | 75.62 ± 0.13 | 75.74 ± 0.18 |
| ImageNet + fine-tune | 10% | 83.31 ± 0.42 | 83.22 ± 0.39 |
| ImageNet + linear probe | 10% | 84.72 ± 0.56 | 84.74 ± 0.57 |
| Scratch | 100% | 75.00 ± 0.49 | 74.76 ± 0.58 |
| SimCLR + linear probe | 100% | 82.41 ± 0.00 | 82.42 ± 0.00 |
| SimCLR + fine-tune | 100% | 83.00 ± 0.64 | 82.99 ± 0.61 |
| ImageNet + linear probe | 100% | 88.40 ± 0.00 | 88.41 ± 0.00 |
| ImageNet + fine-tune | 100% | 90.68 ± 0.53 | 90.66 ± 0.54 |

![Test accuracy vs. label fraction](outputs/figures/label_fraction.png)

- SimCLR pretraining on the unlabeled split adds about 29-31 points over scratch with 10% of the labels and
  about 8 points with all labels. With 10% of the labels it is on par with scratch trained on 100%.
- ImageNet weights are best in every setting (see the overlap caveat under Limitations).
- With 10% of the labels the linear probe beats full fine-tuning for both pretrained models; with 100% the
  order reverses.
- SimCLR reached 78.6% kNN validation accuracy after 200 epochs and was still improving.

Further figures in `outputs/figures/`: confusion matrices, SimCLR training curves and a t-SNE of frozen features.

## Requirements

- NVIDIA GPU with bf16 support (Ampere or newer, e.g. RTX 30/40/50 series). On older cards the
  bf16 autocast in the code should be replaced with float16 and a gradient scaler.
- VRAM: about 5.9 GB was used during SimCLR, the heaviest stage, on the reference machine below
  (including the 2.7 GB of unlabeled images kept on the GPU). 8 GB should be enough.
- RAM: at least 8 GB, 16 GB recommended.
- Disk: about 6 GB for the dataset during setup (3 GB after deleting the archive),
  plus a few hundred MB for outputs and weights.
- Python 3.11-3.13, Linux or WSL2. Native Windows also has a route below, but it is untested.

## Setup

1. Unzip the project and create an environment:

       unzip cmp722_homework.zip && cd cmp722_homework
       python3 -m venv .venv && source .venv/bin/activate

2. Install PyTorch first, then the remaining packages. The version below is the one the code was
   written against (CUDA 13.0). If your driver is too old for it, update the driver or pick another
   CUDA build from https://pytorch.org/get-started/locally/

       pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu130
       pip install -r requirements.txt

3. Check that the GPU is visible (should print `True`, the card name and `True` for bf16):

       python -c "import torch as t; print(t.cuda.is_available(), t.cuda.get_device_name(0), t.cuda.is_bf16_supported(including_emulation=False))"

4. Download STL-10 (2.6 GB) into a directory of your choice and verify it:

       mkdir -p ~/stl10 && cd ~/stl10
       curl -fL -C - -O https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz
       echo "91f7769df0f17e558f3565bffb0c7dfb  stl10_binary.tar.gz" | md5sum -c -
       tar -xzf stl10_binary.tar.gz

   This creates `~/stl10/stl10_binary/` with `train_X.bin`, `train_y.bin`, `unlabeled_X.bin`,
   `test_X.bin` and `test_y.bin`. Under WSL2, keep the data inside the Linux file system
   (not `/mnt/c`), otherwise loading is slow.

## Running

`run_all.sh` takes its settings from environment variables. Set these two in every new terminal,
because the defaults in the code point to the original development machine:

    export PY=python                  # Python of the activated environment
    export STL10_ROOT=~/stl10         # directory that CONTAINS stl10_binary/

Then, from the project directory:

    ./run_all.sh smoke    # 1) short end-to-end check, writes to outputs_smoke/
    ./run_all.sh full     # 2) the real experiments, writes to outputs/

| Variable | Meaning |
|---|---|
| `PY` | Python interpreter to use |
| `STL10_ROOT` | directory that contains `stl10_binary/` |
| `FORCE=1` | start even if other processes are using the GPU |

The script refuses to start when `nvidia-smi` lists another compute process. On a desktop or under
WSL2 ordinary applications may be listed too. If nothing heavy is running, use
`FORCE=1 ./run_all.sh smoke`.

`full` runs four stages in order:

1. SimCLR pretraining on the 100k unlabeled images, 200 epochs (the longest stage).
2. Learning-rate tuning: 24 short runs, validation only.
3. Final runs: 18 full-network runs and 12 linear probes, evaluated on test.
4. Tables and figures.

ImageNet weights (about 45 MB) are downloaded into `torch_home/` on first use, so the first run
needs internet access.

### Time and VRAM

Measured on an NVIDIA RTX 3080 Laptop GPU (16 GB) with PyTorch 2.15 (CUDA 13.2):

| Stage | Time |
|---|---|
| Smoke test | about 20 min (mostly the CPU linear probe on near-random features) |
| SimCLR pretraining, 200 epochs | 1 h 40 min (about 30 s per epoch) |
| Learning-rate tuning, 24 runs | about 42 min (about 104 s per run) |
| Final runs (18 fine-tunes, 12 probes) and analysis | about 32 min |
| Full pipeline | about 3 h |

- On other GPUs, SimCLR prints `seconds` for every epoch. Skip the first one or two epochs, then
  200 x `seconds` estimates the length of the stage.
- Watch memory with `nvidia-smi -l 1`. The smoke test uses the full batch size but only 2048
  images, so expect the full SimCLR run to need about 2.7 GB more than its peak.
- A laptop should be plugged in, set to its performance power profile, kept from sleeping and
  well ventilated. Closing the lid may suspend it.

### Interrupting and resuming

Stop with Ctrl+C and run the same command again. SimCLR continues from its last checkpoint
(every 10 epochs), and finished tuning and final runs are skipped. Because finished runs are
skipped, **delete the output directory after changing code or hyperparameters**:
`outputs_smoke/` for the smoke test, `outputs/` for the full run.

### Native Windows (untested)

`run_all.sh` needs bash, so WSL2 is the easier option. In PowerShell the stages can be run directly
(download and extract the dataset as above, `curl.exe` and `tar` ship with Windows):

    python -m venv .venv; .venv\Scripts\Activate.ps1
    $env:STL10_ROOT = "C:\stl10"
    $env:CMP722_OUT = "$PWD\outputs"
    $env:TORCH_HOME = "$PWD\torch_home"
    python src\pretrain_simclr.py
    python src\run_experiments.py tune
    python src\run_experiments.py final
    python src\analyze.py

For the smoke test, set `CMP722_OUT` to `"$PWD\outputs_smoke"` and add `--smoke` to the first three
Python commands.

## Outputs

| Path under `outputs/` | Content |
|---|---|
| `results.md`, `results.csv` | mean and standard deviation per method and label fraction |
| `results_per_run.csv` | every individual run |
| `figures/` | label-fraction plot, confusion matrices, SimCLR curves, t-SNE |
| `tune/`, `final/` | one JSON file per run, with config, curves and metrics |
| `simclr/` | checkpoint, pretrained backbone and training history |
| `models/` | fine-tuned weights (seed 0, 100% labels) |
| `log.txt` | console log |

Numbers in `outputs_smoke/` are meaningless: they only show that the code runs.

## Code

| File | Role |
|---|---|
| `src/config.py` | paths and all hyperparameters |
| `src/data.py` | STL-10 loading, train/val split, label subsets |
| `src/augment.py` | GPU augmentations |
| `src/models.py` | ResNet-18, SimCLR, NT-Xent, feature extraction |
| `src/pretrain_simclr.py` | self-supervised pretraining |
| `src/finetune.py` | supervised training and linear probe |
| `src/run_experiments.py` | tuning and final experiment grid |
| `src/analyze.py` | tables and figures |
| `src/utils.py` | learning-rate schedule, seeding, safe file writing |

## Troubleshooting

| Problem | Fix |
|---|---|
| `CUDA out of memory` in SimCLR | close other GPU programs. If that is not enough, set `batch_size = 256` and `lr = 0.12` in `SimCLRConfig`, delete `outputs/simclr/`, and state the change in the report |
| `GPU is in use, not starting` | see `FORCE=1` above |
| `nvidia-smi failed` | install or repair the NVIDIA driver |
| `No such file ... anaconda3/bin/python` | `export PY=python` |
| `FileNotFoundError ... .bin` | `STL10_ROOT` must be the parent of `stl10_binary/` |
| `cuda.is_available()` is `False` | driver too old for the CUDA build, or a CPU-only PyTorch was installed |
| `Permission denied: ./run_all.sh` | `chmod +x run_all.sh` |
| `$'\r': command not found` | Windows line endings: `sed -i 's/\r$//' run_all.sh` |
| `made with another config` | move or delete `outputs/simclr/` |
| ImageNet download fails | check the internet connection and rerun, finished work is kept |

## Protocol

- The official 5k train split is divided into 4500 train and 500 validation images (stratified, fixed).
- 10% means 450 images (45 per class). A given seed selects the same images for every method.
- All fully trained models share the architecture, augmentation, step budget and learning-rate grid.
- Learning rate, probe regularisation and checkpoint are selected on validation.
- The 8k test split is evaluated once per final run. The smoke test never reads it.
- SimCLR sees only the unlabeled split.

## Limitations

- STL-10 was drawn from ImageNet, so the ImageNet results may be optimistic because of image overlap.
- SimCLR is pretrained with a single seed. Reported deviations cover labeled-data sampling and
  supervised training, not pretraining. At 100% labels the linear probe has no randomness (std 0).
- The 500-image validation set is larger than the 450-image training set in the 10% setting.
- The hue jitter is a YIQ chroma rotation, an approximation of the HSV jitter used in SimCLR.
- SimCLR hyperparameters are fixed, not tuned.
