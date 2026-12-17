"""Pack the 155 small .h5 slices of each patient into one fast-loading file.

Per patient: keep slices containing brain, crop 192x192 around the brain, normalise each
scan over brain pixels, store as uint8 (0 = background). Safe to stop and run again.
"""
import json
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw/BraTS2020_training_data/content/data"
OUT = ROOT / "data/prepared"
SIZE = 192
SLICES = 155
Z_MIN, Z_MAX = -5.0, 10.0  # normalised range kept in uint8
MIN_BRAIN = 200            # pixels


def window(used, size=SIZE):
    """Start of a window of `size`, centred on the used rows or columns."""
    idx = np.flatnonzero(used)
    return int(np.clip((idx[0] + idx[-1] + 1) // 2 - size // 2, 0, len(used) - size))


def prepare(vol):
    info_path = OUT / f"{vol:03d}.json"
    if info_path.exists():
        return json.loads(info_path.read_text())
    images, labels, slices, seen, overlap = [], [], [], 0, 0
    for s in range(SLICES):
        with h5py.File(RAW / f"volume_{vol}_slice_{s}.h5") as h:
            img, mask = h["image"][:].astype(np.float32), h["mask"][:] > 0
        brain = (img != img[0, 0]).any(-1)  # the corner is always background
        if brain.sum() < MIN_BRAIN and not mask.any():
            continue
        z = (img - img[brain].mean(0)) / (img[brain].std(0) + 1e-6)
        q = np.rint(np.clip((z - Z_MIN) / (Z_MAX - Z_MIN), 0, 1) * 254 + 1)
        images.append((q * brain[..., None]).astype(np.uint8))
        # 0 nothing, 1 core (necrotic/non-enhancing), 2 edema, 3 enhancing
        labels.append((mask * np.array([1, 2, 3])).max(-1).astype(np.uint8))
        overlap += int((mask.sum(-1) > 1).sum())
        slices.append(s)
        seen = seen | brain
    images, labels = np.stack(images), np.stack(labels)
    y, x = window(seen.any(1)), window(seen.any(0))
    crop = np.s_[:, y:y + SIZE, x:x + SIZE]
    np.save(OUT / f"{vol:03d}_image.npy", images[crop].transpose(0, 3, 1, 2))
    np.save(OUT / f"{vol:03d}_label.npy", labels[crop])
    info = {"volume": vol, "slices": slices, "crop": [y, x],
            "tumor_slices": np.flatnonzero(labels[crop].any((1, 2))).tolist(),
            "tumor_pixels": int((labels > 0).sum()),
            "lost_pixels": int((labels > 0).sum() - (labels[crop] > 0).sum()), "overlap": overlap}
    info_path.write_text(json.dumps(info))  # written last: marks the patient as finished
    return info


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    vols = sorted(int(p.name.split("_")[1]) for p in RAW.glob("volume_*_slice_0.h5"))
    info = []
    with Pool(4) as pool:
        for r in pool.imap(prepare, vols):
            info.append(r)
            if len(info) % 50 == 0:
                print(f"{len(info)}/{len(vols)} patients", flush=True)
    # Split by patient, so one person's slices never appear in two sets.
    ids = np.random.default_rng(42).permutation(vols).tolist()
    n = round(len(ids) * 0.15)
    split = {"test": sorted(ids[:n]), "val": sorted(ids[n:2 * n]), "train": sorted(ids[2 * n:])}
    (OUT / "index.json").write_text(json.dumps({"split": split, "volumes": info}))
    print({k: len(v) for k, v in split.items()})
    print("slices:", sum(len(r["slices"]) for r in info), "| with tumor:", sum(len(r["tumor_slices"]) for r in info))
    print(f"tumor pixels: {sum(r['tumor_pixels'] for r in info)}, lost by cropping: "
          f"{sum(r['lost_pixels'] for r in info)}, with two labels: {sum(r['overlap'] for r in info)}")


if __name__ == "__main__":
    main()
