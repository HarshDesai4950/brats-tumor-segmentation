"""Shared pieces: data loading, U-Net, loss and Dice score."""
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from prepare_data import OUT, ROOT, Z_MAX, Z_MIN

OUTPUTS = ROOT / "outputs"
# The three standard BraTS regions, each inside the one before it.
REGIONS = ["whole tumor", "tumor core", "enhancing tumor"]


def load_index():
    index = json.loads((OUT / "index.json").read_text())
    return index["split"], {v["volume"]: v for v in index["volumes"]}


def load_volume(vol):
    return tuple(np.load(OUT / f"{vol:03d}_{k}.npy", mmap_mode="r") for k in ("image", "label"))


class SliceDataset(Dataset):
    """Every tumor slice, plus some tumor-free ones so the model learns to stay silent."""

    def __init__(self, volumes, info, empty_share=0.2):
        rng = np.random.default_rng(0)
        self.items = []
        for v in volumes:
            tumor = info[v]["tumor_slices"]
            empty = np.setdiff1d(np.arange(len(info[v]["slices"])), tumor)
            extra = rng.choice(empty, min(len(empty), round(len(tumor) * empty_share)), replace=False)
            self.items += [(v, int(s)) for s in (*tumor, *extra)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        vol, s = self.items[i]
        image, label = load_volume(vol)
        return torch.from_numpy(image[s].copy()), torch.from_numpy(label[s].copy())


def to_input(image):
    """uint8 -> normalised float, background 0."""
    return ((image.float() - 1) / 254 * (Z_MAX - Z_MIN) + Z_MIN) * (image > 0)


def to_regions(label):
    return torch.stack([label > 0, (label == 1) | (label == 3), label == 3], 1)


def augment(x, y):
    """Random flips, plus brightness and contrast changes per scan type."""
    n = len(x)
    for dim in (2, 3):
        flip = (torch.rand(n, device=x.device) < 0.5)[:, None, None, None]
        x, y = torch.where(flip, x.flip(dim), x), torch.where(flip, y.flip(dim), y)
    scale, shift = ((torch.rand(2, n, x.shape[1], 1, 1, device=x.device) - 0.5) * 0.3)
    return torch.where(x != 0, x * (1 + scale) + shift, x), y


def block(a, b):
    layers = []
    for i in (a, b):
        layers += [nn.Conv2d(i, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class UNet(nn.Module):
    def __init__(self, base=32, depth=5, inputs=4, outputs=3):
        super().__init__()
        w = [base * 2 ** i for i in range(depth)]
        self.down = nn.ModuleList(block(a, b) for a, b in zip([inputs] + w, w))
        self.up = nn.ModuleList(nn.ConvTranspose2d(b, a, 2, stride=2) for a, b in zip(w, w[1:]))
        self.merge = nn.ModuleList(block(2 * a, a) for a in w[:-1])
        self.head = nn.Conv2d(base, outputs, 1)

    def forward(self, x):
        skips = []
        for i, layer in enumerate(self.down):
            x = layer(F.max_pool2d(x, 2) if i else x)
            skips.append(x)
        for i in reversed(range(len(self.up))):
            x = self.merge[i](torch.cat([self.up[i](x), skips[i]], 1))
        return self.head(x)


def loss_fn(logits, target):
    """Cross-entropy plus Dice, so small tumors still count."""
    logits, target = logits.float(), target.float()
    p, dims = logits.sigmoid(), (0, 2, 3)
    dice = (2 * (p * target).sum(dims) + 1) / (p.sum(dims) + target.sum(dims) + 1)
    return F.binary_cross_entropy_with_logits(logits, target) + 1 - dice.mean()


@torch.no_grad()
def predict(model, image, batch=16):
    """Region masks (slices, 3, H, W) for one patient's uint8 image."""
    model.eval()
    out = []
    for i in range(0, len(image), batch):
        x = to_input(torch.from_numpy(image[i:i + batch].copy()).cuda())
        with torch.autocast("cuda", dtype=torch.float16):
            out.append((model(x) > 0).cpu())
    return torch.cat(out)


def dice_score(pred, true):
    """Dice per region over a whole patient; a region absent from both counts as 1."""
    dims = (0, 2, 3)
    total = pred.sum(dims).double() + true.sum(dims).double()
    return torch.where(total > 0, 2 * (pred & true).sum(dims) / total.clamp(min=1), 1.0).numpy()


def score(model, volumes):
    """Dice table, shape (patients, 3)."""
    rows = []
    for v in volumes:
        image, label = load_volume(v)
        rows.append(dice_score(predict(model, image), to_regions(torch.from_numpy(label.copy()))))
    return np.array(rows)
