"""Score the best model on the test patients (never used in training) and draw its outlines."""
import csv
import os

from prepare_data import ROOT

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))  # keep the font cache in this folder

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

from brats import OUTPUTS, REGIONS, UNet, dice_score, load_index, load_volume, predict, to_regions

COLOURS = ["#35c46a", "#ffc21a", "#ff3b4e"]


def draw(vol, image, true, pred, dice):
    s = int(true[:, 0].sum((1, 2)).argmax())  # the slice with the most tumor
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.6))
    panels = [("FLAIR", 0, None), ("T1 with contrast", 2, None), ("Expert outline", 0, true), ("Model outline", 0, pred)]
    for ax, (title, channel, regions) in zip(axes, panels):
        ax.imshow(image[s, channel], cmap="gray")
        for k, colour in enumerate(COLOURS):
            if regions is not None and regions[s, k].any():
                ax.contour(regions[s, k].numpy(), levels=[0.5], colors=colour, linewidths=1.5)
        ax.set_title(title)
        ax.axis("off")
    fig.legend(handles=[Line2D([], [], color=c, label=r) for c, r in zip(COLOURS, REGIONS)],
               loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"Test patient {vol}. Dice: " + ", ".join(f"{r} {d:.2f}" for r, d in zip(REGIONS, dice)))
    fig.savefig(OUTPUTS / f"test_patient_{vol:03d}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    split, _ = load_index()
    ckpt = torch.load(OUTPUTS / "best.pt", map_location="cuda", weights_only=True)
    model = UNet(ckpt["base"]).cuda()
    model.load_state_dict(ckpt["model"])
    rows = []
    for i, v in enumerate(split["test"]):
        image, label = load_volume(v)
        pred, true = predict(model, image), to_regions(torch.from_numpy(label.copy()))
        rows.append(dice_score(pred, true))
        if i < 8:
            draw(v, image, true, pred, rows[-1])
    rows = np.array(rows)
    with open(OUTPUTS / "test_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient", *REGIONS])
        w.writerows([v, *(f"{d:.4f}" for d in r)] for v, r in zip(split["test"], rows))
    print(f"model from epoch {ckpt['epoch']}, {len(rows)} test patients")
    for r, c in zip(REGIONS, rows.T):
        print(f"{r:16s} mean Dice {c.mean():.3f}  median {np.median(c):.3f}  worst {c.min():.3f}")


if __name__ == "__main__":
    main()
