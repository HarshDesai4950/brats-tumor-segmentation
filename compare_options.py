"""Compare the three ways of combining models, on the VALIDATION patients only.

A: first 2D + 3D (current final)   B: new 2D (neighbour slices) + 3D   C: first 2D + new 2D + 3D
Each option gets a few candidate mixes; the mix is chosen with a fair cross-check
(choose on 4/5 of the patients, score on the other 1/5). Writes outputs_compare/report.md.
"""
import json

import numpy as np
import torch

from brats import REGIONS, UNet, dice_score, load_index, load_volume, to_regions
from brats3d import UNet3D, load_grades, probabilities3d
from brats_context import probabilities_context
from ensemble import probabilities2d
from prepare_data import ROOT

OUT = ROOT / "outputs_compare"
FLIPS = [(), (2,), (3,), (2, 3)]
# shares of (first 2D, new 2D, 3D)
OPTIONS = {
    "A: first 2D + 3D": [(1, 0, 0), (0.75, 0, 0.25), (0.6, 0, 0.4), (0.5, 0, 0.5)],
    "B: new 2D + 3D": [(0, 1, 0), (0, 0.75, 0.25), (0, 0.6, 0.4), (0, 0.5, 0.5)],
    "C: all three": [(1 / 3, 1 / 3, 1 / 3), (0.3, 0.3, 0.4), (0.25, 0.25, 0.5), (0.4, 0.2, 0.4), (0.2, 0.4, 0.4)],
}
SIMPLER_WINS_WITHIN = 0.002  # if a simpler option is this close to the best, prefer it


def load(path, model):
    ckpt = torch.load(path, map_location="cuda", weights_only=True)
    model.load_state_dict(ckpt["model"])
    return model.cuda().eval(), ckpt


def main():
    OUT.mkdir(exist_ok=True)
    split, _ = load_index()
    grades = load_grades()
    vols = split["val"]
    low = np.array([grades[v] == "LGG" for v in vols])
    first, _ = load(ROOT / "outputs_2d_unet/best.pt", UNet(32))
    new, c_new = load(ROOT / "outputs_2d_context/best.pt", UNet(32, inputs=12))
    m3, c3 = load(ROOT / "outputs_3d_unet/best.pt", UNet3D(16))
    mixes = [m for ms in OPTIONS.values() for m in ms]
    dice = np.zeros((len(mixes), len(vols), 3))
    for j, v in enumerate(vols):
        image, label = load_volume(v)
        t = to_regions(torch.from_numpy(label.copy()))
        probs = [probabilities2d(first, image), probabilities_context(new, image, FLIPS),
                 probabilities3d(m3, image, c3["patch"])]
        for i, w in enumerate(mixes):
            dice[i, j] = dice_score(sum(a * p for a, p in zip(w, probs) if a) > 0.5, t)
        print(f"{j + 1}/{len(vols)} patients", flush=True)
    np.savez(OUT / "dice.npz", dice=dice, low=low)

    rng = np.random.default_rng(0)
    results, start = {}, 0
    for name, ms in OPTIONS.items():
        d = dice[start:start + len(ms)]
        start += len(ms)
        scores = []
        for _ in range(50):
            r = np.zeros((len(vols), 3))
            for fold in np.array_split(rng.permutation(len(vols)), 5):
                k = d[:, np.setdiff1d(np.arange(len(vols)), fold)].mean((1, 2)).argmax()
                r[fold] = d[k, fold]
            scores.append(r.mean())
        k = d.mean((1, 2)).argmax()
        results[name] = {"fair": float(np.mean(scores)), "mix": ms[k], "dice": d[k].mean(0).tolist(),
                         "low": d[k][low].mean(0).tolist(), "enh_zero": int((d[k][:, 2] == 0).sum()),
                         "models": sum(1 for a in ms[k] if a)}
    best = max(r["fair"] for r in results.values())
    winner = min((n for n, r in results.items() if r["fair"] >= best - SIMPLER_WINS_WITHIN),
                 key=lambda n: (results[n]["models"], -results[n]["fair"]))

    lines = ["# Option comparison (validation patients only)", "",
             f"New 2D model: best round {c_new['epoch']}, its own validation Dice {c_new['val_dice']:.4f}.", "",
             "| Option | Mix (first 2D, new 2D, 3D) | Whole | Core | Enhancing | Average | Fair check | "
             "Low-grade core | Low-grade enhancing | Enhancing = 0 |", "|" + "---|" * 10]
    for n, r in results.items():
        lines.append(f"| {n} | {tuple(round(a, 2) for a in r['mix'])} | " + " | ".join(f"{x:.3f}" for x in r["dice"]) +
                     f" | {np.mean(r['dice']):.4f} | **{r['fair']:.4f}** | {r['low'][1]:.3f} | {r['low'][2]:.3f} | "
                     f"{r['enh_zero']} |")
    lines += ["", f"**Winner: {winner}** (highest fair-check score; a simpler option wins if within "
              f"{SIMPLER_WINS_WITHIN}).", "", "The test patients were not used. The final model was not changed."]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    (OUT / "results.json").write_text(json.dumps({"winner": winner, "results": results}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
