"""2D U-Net that also sees the slices just above and below (3 slices x 4 scans = 12 input channels)."""
import numpy as np
import torch
from torch.utils.data import Dataset

from brats import load_volume, to_input
from prepare_data import ROOT

OUTPUTS_CTX = ROOT / "outputs_2d_context"


def with_neighbours(image, s):
    """Slices s-1, s, s+1 (repeating the edge slice), shape (12, H, W)."""
    idx = np.clip([s - 1, s, s + 1], 0, len(image) - 1)
    return image[idx].reshape(-1, *image.shape[2:])


class ContextDataset(Dataset):
    def __init__(self, items):
        self.items = items  # (patient, slice) pairs, as chosen by SliceDataset

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        vol, s = self.items[i]
        image, label = load_volume(vol)
        return torch.from_numpy(with_neighbours(image, s).copy()), torch.from_numpy(label[s].copy())


@torch.no_grad()
def probabilities_context(model, image, flips=((),), batch=16):
    """Tumor probability (slices, 3, H, W) for one patient, averaged over the given flips."""
    model.eval()
    full = np.concatenate([image[:1], image, image[-1:]])  # edge slices repeated
    out = []
    for i in range(0, len(image), batch):
        n = min(batch, len(image) - i)
        x = np.stack([full[i + k:i + k + 3].reshape(-1, *image.shape[2:]) for k in range(n)])
        x = to_input(torch.from_numpy(x).cuda())
        p = 0
        for f in flips:
            with torch.autocast("cuda", dtype=torch.float16):
                y = model(x.flip(f) if f else x).float().sigmoid()
            p = p + (y.flip(f) if f else y)
        out.append((p / len(flips)).cpu())
    return torch.cat(out)
