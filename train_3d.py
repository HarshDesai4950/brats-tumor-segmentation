"""Train the 3D U-Net into outputs_3d_unet/. If it stops, continue with: python train_3d.py --resume"""
import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from brats import REGIONS, load_index, loss_fn, to_input, to_regions
from brats3d import OUTPUTS_3D, PatchDataset, UNet3D, augment3d, load_grades, score3d


def protect_other_programs():
    """If memory runs out, make Linux stop this training first, not the user's other programs."""
    Path("/proc/self/oom_score_adj").write_text("1000")  # inherited by the loader workers
    torch.cuda.set_per_process_memory_fraction(0.4)      # about 3 GB; asking for more is an error here


def free_mb():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) // 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--steps", type=int, default=500, help="training steps per round")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--patch", type=int, nargs=3, default=[96, 128, 128], help="slices, height, width")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=16, help="U-Net width")
    ap.add_argument("--resume", action="store_true", help="continue from last.pt, with its settings")
    ap.add_argument("--benchmark", type=int, default=0, help="time this many steps and save nothing")
    ap.add_argument("--min-free", type=int, default=350, help="stop if less memory (MB) than this stays free")
    args = ap.parse_args()
    protect_other_programs()

    ckpt = None
    if args.resume:
        ckpt = torch.load(OUTPUTS_3D / "last.pt", map_location="cpu", weights_only=True)
        for k, v in ckpt["args"].items():
            setattr(args, k, v)
    elif not args.benchmark and (OUTPUTS_3D / "last.pt").exists():
        ap.error(f"{OUTPUTS_3D} already holds a model: use --resume, or move that folder first")
    torch.manual_seed(ckpt["round"] if ckpt else 0)
    torch.backends.cudnn.benchmark = True
    split, info = load_index()
    grades = load_grades()
    low = torch.tensor([grades[v] == "LGG" for v in split["val"]]).numpy()
    loader = DataLoader(PatchDataset(split["train"], info, args.patch, args.steps * args.batch), args.batch,
                        num_workers=2, persistent_workers=True)
    model = UNet3D(args.base).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.rounds * args.steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda")
    state = {"model": model, "opt": opt, "sched": sched, "scaler": scaler}
    start, best = 0, 0.0
    if ckpt:
        for k, obj in state.items():
            obj.load_state_dict(ckpt[k])
        start, best = ckpt["round"], ckpt["best"]
    print(f"{args.steps} steps per round, pieces {args.patch} x {args.batch}, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters", flush=True)

    for rnd in range(start + 1, args.rounds + 1):
        model.train()
        t0, total, short = time.time(), 0.0, 0
        for step, (image, label) in enumerate(loader, 1):
            x, y = augment3d(to_input(image.cuda()), to_regions(label.cuda()))
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            loss = loss_fn(logits.flatten(3), y.flatten(3))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
            short = short + 1 if free_mb() < args.min_free else 0
            if short == 5:  # five steps in a row, not just a brief dip
                sys.exit(f"STOPPED: only {free_mb()} MB memory left. Close other programs, then use --resume "
                         f"(finished rounds are saved).")
            if step == 10:
                t10 = time.time()
            if step % 100 == 0:
                print(f"round {rnd} step {step}/{args.steps} loss {total / step:.4f}", flush=True)
            if args.benchmark and step == args.benchmark:
                s = (time.time() - t10) / (step - 10)
                t = time.time()
                score3d(model, split["val"][:3], args.patch)
                val = (time.time() - t) / 3 * len(split["val"])
                print(f"BENCH {s:.3f} s/step, validation {val / 60:.1f} min, round of {args.steps}: "
                      f"{(s * args.steps + val) / 60:.1f} min, {args.rounds} rounds: "
                      f"{args.rounds * (s * args.steps + val) / 3600:.1f} h, GPU peak "
                      f"{torch.cuda.max_memory_reserved() / 1e9:.2f} GB, loss {total / step:.3f}")
                return

        table = score3d(model, split["val"], args.patch)
        dice, low_dice = table.mean(0), table[low].mean(0)
        mean = float(dice.mean())
        OUTPUTS_3D.mkdir(exist_ok=True)
        if mean > best:
            best = mean
            torch.save({"model": model.state_dict(), "base": args.base, "patch": args.patch, "round": rnd,
                        "val_dice": mean}, OUTPUTS_3D / "best.pt")
        torch.save({**{k: o.state_dict() for k, o in state.items()}, "round": rnd, "best": best,
                    "args": {k: getattr(args, k) for k in ("rounds", "steps", "batch", "patch", "lr", "base")}},
                   OUTPUTS_3D / "last.tmp")
        (OUTPUTS_3D / "last.tmp").replace(OUTPUTS_3D / "last.pt")
        minutes = (time.time() - t0) / 60
        with open(OUTPUTS_3D / "log.csv", "w" if rnd == 1 else "a", newline="") as f:
            w = csv.writer(f)
            if rnd == 1:
                w.writerow(["round", "train_loss", *REGIONS, "mean_dice", *(f"low-grade {r}" for r in REGIONS), "minutes"])
            w.writerow([rnd, *(f"{n:.4f}" for n in (total / args.steps, *dice, mean, *low_dice)), f"{minutes:.1f}"])
        print(f"== round {rnd}/{args.rounds} val Dice " + ", ".join(f"{r} {d:.3f}" for r, d in zip(REGIONS, dice))
              + f" | mean {mean:.3f} (best {best:.3f}) | low-grade core {low_dice[1]:.3f} {minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()
