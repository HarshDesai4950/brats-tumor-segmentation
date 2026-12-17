"""Combine the 2D and 3D U-Nets: average their tumor probabilities.

  python ensemble.py tune   choose the mix on the validation patients (the test patients stay unseen)
  python ensemble.py test   score the chosen mix once on the test patients and draw outlines
"""
import json
import os
import sys

import numpy as np
import torch

from brats import REGIONS, UNet, dice_score, load_index, load_volume, to_input, to_regions
from brats3d import UNet3D, load_grades, probabilities3d
from prepare_data import ROOT

WEIGHTS_3D = [0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0]  # share of the 3D model in the average
THRESHOLDS = [0.3, 0.4, 0.5]
SETTINGS = ROOT / "outputs_ensemble/settings.json"


def load_models():
    c2 = torch.load(ROOT / "outputs_2d_unet/best.pt", map_location="cuda", weights_only=True)
    c3 = torch.load(ROOT / "outputs_3d_unet/best.pt", map_location="cuda", weights_only=True)
    m2, m3 = UNet(c2["base"]).cuda().eval(), UNet3D(c3["base"]).cuda().eval()
    m2.load_state_dict(c2["model"])
    m3.load_state_dict(c3["model"])
    return m2, m3, c3["patch"]


@torch.no_grad()
def probabilities2d(model, image):
    """Average over the scan and its left-right, front-back and both-way flips."""
    out = []
    for i in range(0, len(image), 16):
        x = to_input(torch.from_numpy(image[i:i + 16].copy()).cuda())
        p = 0
        for f in [(), (2,), (3,), (2, 3)]:
            with torch.autocast("cuda", dtype=torch.float16):
                y = model(x.flip(f) if f else x).float().sigmoid()
            p = p + (y.flip(f) if f else y)
        out.append((p / 4).cpu())
    return torch.cat(out)


def probabilities3d_flipped(model, image, patch):
    p = 0
    for f in [(), (2,), (3,), (2, 3)]:  # flip height/width of the (slices, channels, H, W) scan
        q = probabilities3d(model, np.ascontiguousarray(np.flip(image, f)) if f else image, patch)
        p = p + (q.flip(f) if f else q)
    return p / 4


def tune():
    split, _ = load_index()
    m2, m3, patch = load_models()
    grades = load_grades()
    low = np.array([grades[v] == "LGG" for v in split["val"]])
    shape = (2, len(WEIGHTS_3D), len(THRESHOLDS), len(low), 3)  # 3D flips off/on, mix, threshold, patient, region
    hit, pred, true = np.zeros(shape), np.zeros(shape), np.zeros((len(low), 3))
    for j, v in enumerate(split["val"]):
        image, label = load_volume(v)
        t = to_regions(torch.from_numpy(label.copy()))
        true[j] = t.sum((0, 2, 3))
        p2 = probabilities2d(m2, image)
        for f, p3 in enumerate([probabilities3d(m3, image, patch), probabilities3d_flipped(m3, image, patch)]):
            for a, w in enumerate(WEIGHTS_3D):
                p = (1 - w) * p2 + w * p3
                for b, th in enumerate(THRESHOLDS):
                    q = p > th
                    hit[f, a, b, j], pred[f, a, b, j] = (q & t).sum((0, 2, 3)), q.sum((0, 2, 3))
        print(f"{j + 1}/{len(low)} patients", flush=True)
    total = pred + true
    dice = np.where(total > 0, 2 * hit / np.maximum(total, 1), 1.0)
    np.savez(ROOT / "outputs_ensemble/tuning.npz", dice=dice, low=low)

    def row(name, d):
        print(f"{name:42s} {d.mean(0).round(3)} mean {d.mean():.4f} | low-grade {d[low].mean(0).round(3)} | "
              f"worst-10 mean {np.sort(d.mean(1))[:10].mean():.3f}")

    base = THRESHOLDS.index(0.5)
    print("regions:", REGIONS)
    for f, name in enumerate(["3D plain", "3D flips"]):
        for a, w in enumerate(WEIGHTS_3D):
            row(f"{name}, 3D share {w:.2f}, threshold 0.5", dice[f, a, base])
    # pick settings for each region separately, with an honest check: choose on 4/5, score the other 1/5
    def choose(idx):
        return [np.unravel_index(dice[:, :, :, idx, r].mean(-1).argmax(), dice.shape[:3]) for r in range(3)]

    def apply(choice, idx):
        return np.stack([dice[(*choice[r], idx, r)] for r in range(3)], -1)

    rng, scores = np.random.default_rng(0), []
    for _ in range(20):
        d = np.zeros((len(low), 3))
        for fold in np.array_split(rng.permutation(len(low)), 5):
            d[fold] = apply(choose(np.setdiff1d(np.arange(len(low)), fold)), fold)
        scores.append(d.mean(0))
    print("cross-checked tuned mix:", np.mean(scores, 0).round(4), np.mean(scores).round(4))
    choice = choose(np.arange(len(low)))
    settings = {r: {"flip_3d": bool(c[0]), "share_3d": WEIGHTS_3D[c[1]], "threshold": THRESHOLDS[c[2]]}
                for r, c in zip(REGIONS, choice)}
    row("chosen mix (optimistic)", apply(choice, np.arange(len(low))))
    row("2D alone (flips, 0.5)", dice[0, 0, base])
    row("3D alone (flips, 0.5)", dice[1, -1, base])
    SETTINGS.write_text(json.dumps(settings, indent=1))
    print(json.dumps(settings, indent=1))
    print("NOTE: the cross-check showed per-region tuning does not carry over to new patients; "
          "test() uses one mix: 40% 3D (no 3D flips, they gave nothing), threshold 0.5, chosen in 201/250 fair checks")


FINAL = {"share_3d": 0.4, "threshold": 0.5}


def test():
    """Score 2D alone, 3D alone and the final mix once on the test patients, and draw outlines."""
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    out = ROOT / "outputs_ensemble"
    split, _ = load_index()
    grades = load_grades()
    m2, m3, patch = load_models()
    rows = []
    colours = ["#35c46a", "#ffc21a", "#ff3b4e"]
    for i, v in enumerate(split["test"]):
        image, label = load_volume(v)
        t = to_regions(torch.from_numpy(label.copy()))
        p2, p3 = probabilities2d(m2, image), probabilities3d(m3, image, patch)
        mix = (1 - FINAL["share_3d"]) * p2 + FINAL["share_3d"] * p3 > FINAL["threshold"]
        d = [dice_score(p > 0.5, t) for p in (p2, p3)] + [dice_score(mix, t)]
        rows.append([v, grades[v], *np.concatenate(d)])
        if i < 8:
            s = int(t[:, 0].sum((1, 2)).argmax())
            fig, axes = plt.subplots(1, 5, figsize=(19, 4.6))
            panels = [("FLAIR", 0, None), ("T1 with contrast", 2, None), ("Expert", 0, t),
                      ("2D model only", 0, p2 > 0.5), ("Final: 2D + 3D", 0, mix)]
            for ax, (title, ch, reg) in zip(axes, panels):
                ax.imshow(image[s, ch], cmap="gray")
                for k, c in enumerate(colours):
                    if reg is not None and reg[s, k].any():
                        ax.contour(reg[s, k].numpy(), levels=[0.5], colors=c, linewidths=1.4)
                ax.set_title(title)
                ax.axis("off")
            fig.legend(handles=[Line2D([], [], color=c, label=r) for c, r in zip(colours, REGIONS)],
                       loc="lower center", ncol=3, frameon=False)
            fig.suptitle(f"Test patient {v} ({grades[v]}). Final Dice: " +
                         ", ".join(f"{r} {x:.2f}" for r, x in zip(REGIONS, d[2])))
            fig.savefig(out / f"test_patient_{v:03d}.png", dpi=100, bbox_inches="tight")
            plt.close(fig)
    head = ["patient", "grade"] + [f"{m} {r}" for m in ("2D", "3D", "final") for r in REGIONS]
    with open(out / "test_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows([r[0], r[1], *(f"{x:.4f}" for x in r[2:])] for r in rows)
    d = np.array([r[2:] for r in rows], float).reshape(len(rows), 3, 3)
    low = np.array([r[1] == "LGG" for r in rows])
    print(f"{len(rows)} test patients ({low.sum()} low-grade)")
    for m, name in enumerate(["2D (flips)", "3D", "final 2D + 3D"]):
        print(f"{name:15s} {d[:, m].mean(0).round(3)} mean {d[:, m].mean():.4f} | low-grade "
              f"{d[low, m].mean(0).round(3)} | enhancing 0 for {(d[:, m, 2] == 0).sum()} patients")


if __name__ == "__main__":
    (ROOT / "outputs_ensemble").mkdir(exist_ok=True)
    {"tune": tune, "test": test}[sys.argv[1]]()
