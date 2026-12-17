"""Train the 2D U-Net with neighbouring slices and extra low-grade patients, into outputs_2d_context/.
Same settings as train.py otherwise, so the two can be compared fairly on the validation patients.
If it stops, continue with: python train_2d_context.py --resume"""
import argparse
import csv
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from brats import REGIONS, SliceDataset, UNet, augment, dice_score, load_index, load_volume, loss_fn, to_input, to_regions
from brats3d import load_grades
from brats_context import OUTPUTS_CTX, ContextDataset, probabilities_context
from train_3d import free_mb, protect_other_programs


def score(model, volumes):
    rows = []
    for v in volumes:
        image, label = load_volume(v)
        rows.append(dice_score(probabilities_context(model, image) > 0.5, to_regions(torch.from_numpy(label.copy()))))
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--low-grade-weight", type=float, default=2.0)
    ap.add_argument("--min-free", type=int, default=350)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--benchmark", type=int, default=0)
    args = ap.parse_args()
    protect_other_programs()

    ckpt = None
    if args.resume:
        ckpt = torch.load(OUTPUTS_CTX / "last.pt", map_location="cpu", weights_only=True)
        for k, v in ckpt["args"].items():
            setattr(args, k, v)
    elif not args.benchmark and (OUTPUTS_CTX / "last.pt").exists():
        ap.error(f"{OUTPUTS_CTX} already holds a model: use --resume, or move that folder first")
    torch.manual_seed(ckpt["epoch"] if ckpt else 0)
    torch.backends.cudnn.benchmark = True
    split, info = load_index()
    grades = load_grades()
    items = SliceDataset(split["train"], info).items  # same slices as the first 2D model
    weights = [args.low_grade_weight if grades[v] == "LGG" else 1.0 for v, _ in items]
    loader = DataLoader(ContextDataset(items), args.batch, drop_last=True, num_workers=2, persistent_workers=True,
                        sampler=WeightedRandomSampler(weights, len(items), replacement=True))
    low = np.array([grades[v] == "LGG" for v in split["val"]])
    model = UNet(args.base, inputs=12).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(loader), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda")
    state = {"model": model, "opt": opt, "sched": sched, "scaler": scaler}
    start, best = 0, 0.0
    if ckpt:
        for k, obj in state.items():
            obj.load_state_dict(ckpt[k])
        start, best = ckpt["epoch"], ckpt["best"]
    print(f"{len(items)} slices, {len(loader)} steps per epoch, low-grade share of draws "
          f"{sum(w for w in weights if w > 1) / sum(weights):.2f}", flush=True)

    for epoch in range(start + 1, args.epochs + 1):
        model.train()
        t0, total, short = time.time(), 0.0, 0
        for step, (image, label) in enumerate(loader, 1):
            x, y = augment(to_input(image.cuda()), to_regions(label.cuda()))
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
            short = short + 1 if free_mb() < args.min_free else 0
            if short == 5:
                sys.exit(f"STOPPED: only {free_mb()} MB memory left. Close other programs, then use --resume.")
            if step == 20:
                t20 = time.time()
            if step % 200 == 0:
                print(f"epoch {epoch} step {step}/{len(loader)} loss {total / step:.4f}", flush=True)
            if args.benchmark and step == args.benchmark:
                s = (time.time() - t20) / (step - 20)
                t = time.time()
                score(model, split["val"][:5])
                val = (time.time() - t) / 5 * len(split["val"])
                print(f"BENCH {s:.3f} s/step, {(s * len(loader) + val) / 60:.1f} min per epoch, "
                      f"{args.epochs * (s * len(loader) + val) / 3600:.1f} h total, "
                      f"GPU peak {torch.cuda.max_memory_reserved() / 1e9:.2f} GB, loss {total / step:.3f}")
                return

        table = score(model, split["val"])
        dice, low_dice = table.mean(0), table[low].mean(0)
        mean = float(dice.mean())
        OUTPUTS_CTX.mkdir(exist_ok=True)
        if mean > best:
            best = mean
            torch.save({"model": model.state_dict(), "base": args.base, "epoch": epoch, "val_dice": mean},
                       OUTPUTS_CTX / "best.pt")
        torch.save({**{k: o.state_dict() for k, o in state.items()}, "epoch": epoch, "best": best,
                    "args": {k: getattr(args, k) for k in ("epochs", "batch", "lr", "base", "low_grade_weight")}},
                   OUTPUTS_CTX / "last.tmp")
        (OUTPUTS_CTX / "last.tmp").replace(OUTPUTS_CTX / "last.pt")
        minutes = (time.time() - t0) / 60
        with open(OUTPUTS_CTX / "log.csv", "w" if epoch == 1 else "a", newline="") as f:
            w = csv.writer(f)
            if epoch == 1:
                w.writerow(["epoch", "train_loss", *REGIONS, "mean_dice", *(f"low-grade {r}" for r in REGIONS), "minutes"])
            w.writerow([epoch, *(f"{n:.4f}" for n in (total / len(loader), *dice, mean, *low_dice)), f"{minutes:.1f}"])
        print(f"== epoch {epoch}/{args.epochs} val Dice " + ", ".join(f"{r} {d:.3f}" for r, d in zip(REGIONS, dice))
              + f" | mean {mean:.3f} (best {best:.3f}) | low-grade core {low_dice[1]:.3f} enhancing {low_dice[2]:.3f}"
              f" {minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()
