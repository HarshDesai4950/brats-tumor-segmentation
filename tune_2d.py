"""Try no-retraining improvements of the 2D U-Net on the validation patients only."""
import numpy as np
import pandas as pd
import torch

from brats import UNet, load_index, load_volume, to_input, to_regions
from prepare_data import ROOT

THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
MIN_ET = [0, 50, 100, 200, 300, 500, 1000, 1500]  # fewer predicted enhancing pixels than this -> none


@torch.no_grad()
def probabilities(model, image, flips):
    out = []
    for i in range(0, len(image), 16):
        x = to_input(torch.from_numpy(image[i:i + 16].copy()).cuda())
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(sum(model(x.flip(f) if f else x).flip(f).float().sigmoid() if f else
                           model(x).float().sigmoid() for f in flips) / len(flips))
    return torch.cat(out)


def main():
    split, _ = load_index()
    ckpt = torch.load(ROOT / "outputs_2d_unet/best.pt", map_location="cuda", weights_only=True)
    model = UNet(ckpt["base"]).cuda().eval()
    model.load_state_dict(ckpt["model"])
    names = pd.read_csv(ROOT / "data/raw/BraTS2020_training_data/content/data/name_mapping.csv")
    grade = {int(i[-3:]): g for i, g in zip(names.BraTS_2020_subject_ID, names.Grade)}
    low = np.array([grade[v] == "LGG" for v in split["val"]])
    modes = {"plain": [()], "flips": [(), (2,), (3,), (2, 3)]}
    # hit and predicted pixels: mode, patient, threshold, region
    hit, pred = (np.zeros((2, len(low), len(THRESHOLDS), 3)) for _ in range(2))
    true = np.zeros((len(low), 3))
    for j, v in enumerate(split["val"]):
        image, label = load_volume(v)
        t = to_regions(torch.from_numpy(label.copy()).cuda())
        true[j] = t.sum((0, 2, 3)).cpu()
        for m, flips in enumerate(modes.values()):
            p = probabilities(model, image, flips)
            for k, th in enumerate(THRESHOLDS):
                q = p > th
                hit[m, j, k], pred[m, j, k] = (q & t).sum((0, 2, 3)).cpu(), q.sum((0, 2, 3)).cpu()
    np.savez(ROOT / "outputs_2d_unet/tuning.npz", hit=hit, pred=pred, true=true, low=low)

    def dice(m, k, min_et=0):
        h, p = hit[m][np.arange(len(low))[:, None], k, range(3)].copy(), pred[m][np.arange(len(low))[:, None], k, range(3)].copy()
        drop = p[:, 2] < min_et
        h[drop, 2] = p[drop, 2] = 0
        total = p + true
        return np.where(total > 0, 2 * h / np.maximum(total, 1), 1.0)

    def show(name, d):
        print(f"{name:34s} all {d.mean(0).round(3)} mean {d.mean():.4f} | low-grade {d[low].mean(0).round(3)}")

    half = np.full(3, THRESHOLDS.index(0.5))
    for m, name in enumerate(modes):
        show(name, dice(m, half))
        for k, th in enumerate(THRESHOLDS):
            show(f"  {name} threshold {th}", dice(m, np.full(3, k)))
        for s in MIN_ET[1:]:
            print(f"  {name} min ET {s}: ET {dice(m, half, s)[:, 2].mean():.4f}")

    # Honest estimate: choose settings on 4/5 of the patients, score the other 1/5, repeated.
    def choose(idx, m=1):
        k = np.array([np.argmax([dice(m, np.full(3, k))[idx, r].mean() for k in range(len(THRESHOLDS))]) for r in range(3)])
        s = max(MIN_ET, key=lambda s: dice(m, k, s)[idx, 2].mean())
        return k, s
    rng, scores = np.random.default_rng(0), []
    for _ in range(20):
        d = np.zeros((len(low), 3))
        for fold in np.array_split(rng.permutation(len(low)), 5):
            d[fold] = dice(1, *choose(np.setdiff1d(np.arange(len(low)), fold)))[fold]
        scores.append(d.mean(0))
    print("cross-checked flips + tuned:", np.mean(scores, 0).round(4), np.mean(scores).round(4))
    k, s = choose(np.arange(len(low)))
    print("chosen on all:", [THRESHOLDS[i] for i in k], "min ET", s)
    show("flips + tuned (optimistic)", dice(1, k, s))
    diff = dice(1, half).mean(1) - dice(0, half).mean(1)
    print(f"flips vs plain: better for {(diff > 0).sum()}/{len(low)} patients, mean gain {diff.mean():.4f} +- {diff.std(ddof=1) / len(low) ** .5:.4f}")


if __name__ == "__main__":
    main()
