"""3D U-Net parts: random 3D pieces of each patient's scan, the model, and whole-patient prediction."""
import csv

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from brats import dice_score, load_volume, to_input, to_regions
from prepare_data import RAW, ROOT

OUTPUTS_3D = ROOT / "outputs_3d_unet"


def load_grades():
    """Patient number -> HGG (high-grade) or LGG (low-grade)."""
    with open(RAW / "name_mapping.csv") as f:
        return {int(r["BraTS_2020_subject_ID"][-3:]): r["Grade"] for r in csv.DictReader(f)}


class PatchDataset(Dataset):
    """Random 3D pieces. Low-grade patients are drawn more often, as the 2D model was weak on them."""

    def __init__(self, volumes, info, patch, length, low_grade_weight=2.0, tumor_share=0.7):
        grades = load_grades()
        self.volumes, self.info, self.patch = volumes, info, patch
        self.length, self.tumor_share = length, tumor_share
        self.weights = torch.tensor([low_grade_weight if grades[v] == "LGG" else 1.0 for v in volumes])

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        # torch's random numbers, so every worker and round gets different pieces
        vol = self.volumes[int(torch.multinomial(self.weights, 1))]
        image, label = load_volume(vol)
        shape = np.array(label.shape)
        centre = np.array([int(torch.randint(n, (1,))) for n in shape])
        tumor = self.info[vol]["tumor_slices"]
        if tumor and torch.rand(1) < self.tumor_share:
            s = tumor[int(torch.randint(len(tumor), (1,)))]
            points = np.argwhere(label[s])
            centre = np.array([s, *points[int(torch.randint(len(points), (1,)))]])
        start = np.clip(centre - np.array(self.patch) // 2, 0, np.maximum(shape - self.patch, 0))
        z, y, x = (slice(int(a), int(a) + p) for a, p in zip(start, self.patch))
        img, lab = image[z, :, y, x].transpose(1, 0, 2, 3), label[z, y, x]
        pad = self.patch[0] - lab.shape[0]  # a few scans may have fewer slices than the piece
        return (torch.from_numpy(np.pad(img, ((0, 0), (0, pad), (0, 0), (0, 0)))),
                torch.from_numpy(np.pad(lab, ((0, pad), (0, 0), (0, 0)))))


def augment3d(x, y):
    n = len(x)
    for dim in (2, 3, 4):
        flip = (torch.rand(n, device=x.device) < 0.5)[:, None, None, None, None]
        x, y = torch.where(flip, x.flip(dim), x), torch.where(flip, y.flip(dim), y)
    scale, shift = (torch.rand(2, n, x.shape[1], 1, 1, 1, device=x.device) - 0.5) * 0.3
    return torch.where(x != 0, x * (1 + scale) + shift, x), y


def block(a, b):
    layers = []
    for i in (a, b):
        layers += [nn.Conv3d(i, b, 3, padding=1, bias=False), nn.InstanceNorm3d(b, affine=True),
                   nn.LeakyReLU(0.01, inplace=True)]
    return nn.Sequential(*layers)


class UNet3D(nn.Module):
    def __init__(self, base=16, depth=5, inputs=4, outputs=3):
        super().__init__()
        w = [base * 2 ** i for i in range(depth)]
        self.down = nn.ModuleList(block(a, b) for a, b in zip([inputs] + w, w))
        self.up = nn.ModuleList(nn.ConvTranspose3d(b, a, 2, stride=2) for a, b in zip(w, w[1:]))
        self.merge = nn.ModuleList(block(2 * a, a) for a in w[:-1])
        self.head = nn.Conv3d(base, outputs, 1)

    def forward(self, x):
        skips = []
        for i, layer in enumerate(self.down):
            x = layer(F.max_pool3d(x, 2) if i else x)
            skips.append(x)
        for i in reversed(range(len(self.up))):
            x = self.merge[i](torch.cat([self.up[i](x), skips[i]], 1))
        return self.head(x)


def starts(size, patch):
    """Window starts covering `size` with at least half overlap."""
    if size <= patch:
        return [0]
    return np.linspace(0, size - patch, int(np.ceil((size - patch) / (patch / 2))) + 1).round().astype(int).tolist()


@torch.no_grad()
def probabilities3d(model, image, patch):
    """Tumor probability (slices, 3, H, W) for one patient, averaged over overlapping pieces."""
    model.eval()
    depth = image.shape[0]
    full = torch.from_numpy(np.pad(image, ((0, max(0, patch[0] - depth)), (0, 0), (0, 0), (0, 0))).transpose(1, 0, 2, 3))
    # pieces count more near their centre, where the model sees the most surroundings
    weight = torch.ones(1)
    for p in patch:
        line = torch.exp(-0.5 * ((torch.arange(p) - (p - 1) / 2) / (p / 4)) ** 2)
        weight = weight[..., None] * line
    weight = weight[0]
    total, count = torch.zeros(3, *full.shape[1:]), torch.zeros(full.shape[1:])
    for z in starts(full.shape[1], patch[0]):
        for y in starts(full.shape[2], patch[1]):
            for x in starts(full.shape[3], patch[2]):
                at = (slice(z, z + patch[0]), slice(y, y + patch[1]), slice(x, x + patch[2]))
                with torch.autocast("cuda", dtype=torch.float16):
                    p = model(to_input(full[(slice(None), *at)][None].cuda()))
                total[(slice(None), *at)] += p[0].float().sigmoid().cpu() * weight
                count[at] += weight
    return (total / count)[:, :depth].transpose(0, 1)


def score3d(model, volumes, patch):
    """Dice table, shape (patients, 3)."""
    rows = []
    for v in volumes:
        image, label = load_volume(v)
        rows.append(dice_score(probabilities3d(model, image, patch) > 0.5, to_regions(torch.from_numpy(label.copy()))))
    return np.array(rows)
