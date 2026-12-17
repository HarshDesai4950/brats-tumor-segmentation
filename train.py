"""Train the U-Net. If it stops, continue with: python train.py --resume"""
import argparse
import csv
import time

import torch
from torch.utils.data import DataLoader

from brats import OUTPUTS, REGIONS, SliceDataset, UNet, augment, load_index, loss_fn, score, to_input, to_regions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=32, help="U-Net width")
    ap.add_argument("--resume", action="store_true", help="continue from outputs/last.pt, with its settings")
    ap.add_argument("--benchmark", type=int, default=0, help="time this many steps and save nothing")
    args = ap.parse_args()

    OUTPUTS.mkdir(exist_ok=True)
    ckpt = None
    if args.resume:
        ckpt = torch.load(OUTPUTS / "last.pt", map_location="cpu", weights_only=True)
        for k, v in ckpt["args"].items():
            setattr(args, k, v)
    torch.manual_seed(ckpt["epoch"] if ckpt else 0)
    torch.backends.cudnn.benchmark = True
    split, info = load_index()
    loader = DataLoader(SliceDataset(split["train"], info), args.batch, shuffle=True, drop_last=True,
                        num_workers=2, persistent_workers=True)
    model = UNet(args.base).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(loader), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda")
    state = {"model": model, "opt": opt, "sched": sched, "scaler": scaler}
    start, best = 0, 0.0
    if ckpt:
        for k, obj in state.items():
            obj.load_state_dict(ckpt[k])
        start, best = ckpt["epoch"], ckpt["best"]
    print(f"{len(loader.dataset)} slices, {len(loader)} steps per epoch, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters", flush=True)

    for epoch in range(start + 1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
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
            if step == 20:
                t20 = time.time()
            if step % 200 == 0:
                print(f"epoch {epoch} step {step}/{len(loader)} loss {total / step:.4f}", flush=True)
            if args.benchmark and step == args.benchmark:
                s = (time.time() - t20) / (step - 20)
                t = time.time()
                score(model, split["val"][:5])
                val = (time.time() - t) / 5 * len(split["val"])
                print(f"{s:.3f} s/step, {s * len(loader) / 60:.1f} min training + {val / 60:.1f} min validation "
                      f"per epoch, GPU peak {torch.cuda.max_memory_reserved() / 1e9:.2f} GB, loss {total / step:.3f}")
                return

        dice = score(model, split["val"]).mean(0)
        mean = float(dice.mean())
        if mean > best:
            best = mean
            torch.save({"model": model.state_dict(), "base": args.base, "epoch": epoch, "val_dice": mean},
                       OUTPUTS / "best.pt")
        torch.save({**{k: o.state_dict() for k, o in state.items()}, "epoch": epoch, "best": best,
                    "args": {k: getattr(args, k) for k in ("epochs", "batch", "lr", "base")}}, OUTPUTS / "last.tmp")
        (OUTPUTS / "last.tmp").replace(OUTPUTS / "last.pt")
        minutes = (time.time() - t0) / 60
        with open(OUTPUTS / "log.csv", "w" if epoch == 1 else "a", newline="") as f:
            w = csv.writer(f)
            if epoch == 1:
                w.writerow(["epoch", "train_loss", *REGIONS, "mean_dice", "minutes"])
            w.writerow([epoch, *(f"{n:.4f}" for n in (total / len(loader), *dice, mean)), f"{minutes:.1f}"])
        print(f"== epoch {epoch}/{args.epochs} val Dice " + ", ".join(f"{r} {d:.3f}" for r, d in zip(REGIONS, dice))
              + f" | mean {mean:.3f} (best {best:.3f}) {minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()
