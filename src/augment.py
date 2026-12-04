"""Batched, per-sample augmentations that run on the GPU. Input: uint8 NCHW, output: normalised float."""
import math

import torch
import torch.nn.functional as F

import config as C


def to_float(x):
    return x.float().div_(255)


def normalize(x):
    mean = torch.tensor(C.MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(C.STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def _u(n, lo, hi, device):
    return torch.empty(n, device=device).uniform_(lo, hi)


def random_resized_crop_flip(x, scale, ratio=(3 / 4, 4 / 3)):
    n, d = x.size(0), x.device
    area = _u(n, *scale, d)
    log_r = _u(n, math.log(ratio[0]), math.log(ratio[1]), d)
    w = (area * log_r.exp()).sqrt().clamp(max=1)
    h = (area / log_r.exp()).sqrt().clamp(max=1)
    cx, cy = _u(n, -1, 1, d) * (1 - w), _u(n, -1, 1, d) * (1 - h)
    sign = torch.where(torch.rand(n, device=d) < 0.5, -1.0, 1.0)
    zero = torch.zeros_like(w)
    theta = torch.stack([torch.stack([w * sign, zero, cx], 1),
                         torch.stack([zero, h, cy], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


_YIQ = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])


def _gray(x):
    w = torch.tensor([0.299, 0.587, 0.114], device=x.device).view(1, 3, 1, 1)
    return (x * w).sum(1, keepdim=True)


def color_jitter(x, brightness, contrast, saturation, hue, p):
    n, d = x.size(0), x.device
    v = lambda t: t.view(n, 1, 1, 1)
    out = x
    for op in torch.randperm(4).tolist():   # random op order, shared by the batch
        if op == 0:
            out = out * v(_u(n, 1 - brightness, 1 + brightness, d))
        elif op == 1:
            m = _gray(out).mean((2, 3), keepdim=True)
            out = m + (out - m) * v(_u(n, 1 - contrast, 1 + contrast, d))
        elif op == 2:
            g = _gray(out)
            out = g + (out - g) * v(_u(n, 1 - saturation, 1 + saturation, d))
        elif hue > 0:                       # hue shift as a chroma rotation in YIQ space
            a = _u(n, -hue, hue, d) * 2 * math.pi
            rot = torch.zeros(n, 3, 3, device=d)
            rot[:, 0, 0] = 1
            rot[:, 1, 1], rot[:, 1, 2] = a.cos(), -a.sin()
            rot[:, 2, 1], rot[:, 2, 2] = a.sin(), a.cos()
            yiq = _YIQ.to(d)
            m = torch.linalg.inv(yiq) @ rot @ yiq
            out = torch.bmm(m, out.flatten(2)).view_as(out)
        out = out.clamp(0, 1)
    keep = v(torch.rand(n, device=d) < p)
    return torch.where(keep, out, x)


def random_gray(x, p):
    keep = (torch.rand(x.size(0), device=x.device) < p).view(-1, 1, 1, 1)
    return torch.where(keep, _gray(x).expand_as(x), x)


def random_blur(x, p, sigma=(0.1, 2.0), k=9):
    n, d = x.size(0), x.device
    t = torch.arange(k, device=d).float() - k // 2
    s = _u(n, *sigma, d).view(n, 1)
    g = torch.exp(-t.view(1, k) ** 2 / (2 * s ** 2))
    g = (g / g.sum(1, keepdim=True)).repeat_interleave(3, 0)           # one kernel per image channel
    y = x.reshape(1, 3 * n, *x.shape[2:])
    y = F.pad(y, (k // 2,) * 4, mode="reflect")
    y = F.conv2d(y, g.view(3 * n, 1, 1, k), groups=3 * n)
    y = F.conv2d(y, g.view(3 * n, 1, k, 1), groups=3 * n).view_as(x)
    keep = (torch.rand(n, device=d) < p).view(n, 1, 1, 1)
    return torch.where(keep, y, x)


@torch.no_grad()
def simclr_view(x):
    """SimCLR augmentation; call twice to get the two views."""
    x = random_resized_crop_flip(to_float(x), (0.2, 1.0))
    x = color_jitter(x, 0.4, 0.4, 0.4, 0.1, p=0.8)
    x = random_gray(x, 0.2)
    x = random_blur(x, 0.5)
    return normalize(x)


@torch.no_grad()
def train_view(x):
    """Supervised augmentation, identical for scratch / SimCLR / ImageNet initialisation."""
    x = random_resized_crop_flip(to_float(x), (0.35, 1.0))
    x = color_jitter(x, 0.2, 0.2, 0.2, 0.0, p=0.8)
    return normalize(x)


@torch.no_grad()
def eval_view(x):
    return normalize(to_float(x))
