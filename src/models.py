import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

import augment
import config as C

FEAT_DIM = 512


def backbone(init, simclr_ckpt=None):
    """ResNet-18 without its classifier. The standard 7x7 stem is kept for every
    initialisation, so the only difference between methods is the starting weights."""
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if init == "imagenet" else None)
    net.fc = nn.Identity()
    if init == "simclr":
        path = simclr_ckpt or C.OUT_DIR / "simclr" / "backbone.pt"
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    elif init not in ("scratch", "imagenet"):
        raise ValueError(init)
    return net


class Classifier(nn.Module):
    def __init__(self, init):
        super().__init__()
        self.backbone = backbone(init)
        self.fc = nn.Linear(FEAT_DIM, C.NUM_CLASSES)

    def forward(self, x):
        return self.fc(self.backbone(x))


class SimCLR(nn.Module):
    def __init__(self, hidden, dim):
        super().__init__()
        self.backbone = backbone("scratch")
        self.proj = nn.Sequential(nn.Linear(FEAT_DIM, hidden, bias=False), nn.BatchNorm1d(hidden),
                                  nn.ReLU(inplace=True), nn.Linear(hidden, dim))

    def forward(self, x):
        return self.proj(self.backbone(x))


def nt_xent(z1, z2, temperature):
    """NT-Xent loss in float32: each view must pick its partner out of 2N-1 candidates."""
    z = F.normalize(torch.cat([z1, z2]).float(), dim=1)
    n = z1.size(0)
    sim = z @ z.T / temperature
    sim.fill_diagonal_(float("-inf"))
    target = torch.arange(2 * n, device=z.device).roll(n)
    return F.cross_entropy(sim, target)


@torch.no_grad()
def extract(net, x, device, batch_size=512):
    """Run `net` in eval mode over uint8 images, returns float32 outputs on CPU."""
    was_training = net.training
    net.eval()
    out = []
    for i in range(0, len(x), batch_size):
        xb = augment.eval_view(x[i:i + batch_size].to(device))
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out.append(net(xb).float().cpu())
    net.train(was_training)
    return torch.cat(out)


def knn_accuracy(train_f, train_y, val_f, val_y, k=20, temperature=0.07):
    """Cosine kNN, used only to monitor SimCLR on the validation split."""
    train_f, val_f = F.normalize(train_f, dim=1), F.normalize(val_f, dim=1)
    w, idx = (val_f @ train_f.T).topk(k, dim=1)
    votes = torch.zeros(len(val_f), C.NUM_CLASSES)
    votes.scatter_add_(1, train_y[idx], (w / temperature).exp())
    return (votes.argmax(1) == val_y).float().mean().item()
