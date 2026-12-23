"""Train BoneAgeNet. Re-running the same command resumes an interrupted run."""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from data import PROCESSED, ROOT, HandDataset
from model import BoneAgeNet


def load_split(name, subset=0, seed=0):
    df = pd.read_csv(PROCESSED / "splits.csv")
    df = df[df.split == name]
    return df.sample(min(subset, len(df)), random_state=seed) if subset else df


def loader(df, stats, size, batch, train, workers):
    ds = HandDataset(df, PROCESSED / f"images_{size}.npy", stats["mean"], stats["std"], train)
    return torch.utils.data.DataLoader(ds, batch, shuffle=train, drop_last=train, num_workers=workers,
                                       pin_memory=True, persistent_workers=workers > 0)


@torch.no_grad()
def predict(model, dl, stats, device):
    """Predicted bone age in months, in loader order."""
    model.eval()
    out = []
    for x, male, _ in dl:
        x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            out.append(model(x, male.to(device)).float().cpu())
    return torch.cat(out).numpy() * stats["std"] + stats["mean"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="full")
    p.add_argument("--subset", type=int, default=0, help="train on this many images (0 = all)")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=2, help="batches per optimizer step")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stats = json.loads((PROCESSED / "stats.json").read_text())
    train_df, val_df = load_split("train", a.subset, a.seed), load_split("val")
    train_dl = loader(train_df, stats, a.size, a.batch, True, a.workers)
    val_dl = loader(val_df, stats, a.size, a.batch * 2, False, 2)
    baseline = np.abs(val_df.boneage - stats["mean"]).mean()
    print(f"{len(train_df)} train, {len(val_df)} val, baseline MAE {baseline:.2f} months", flush=True)

    model = BoneAgeNet().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    steps = len(train_dl) // a.accum
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps * a.epochs, pct_start=0.1)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    loss_fn = torch.nn.L1Loss()

    ckpt = ROOT / "checkpoints"
    last, best_path = ckpt / f"{a.name}_last.pt", ckpt / f"{a.name}_best.pt"
    start, best, history = 0, float("inf"), []
    if last.exists():
        s = torch.load(last, map_location=device, weights_only=True)
        if s["args"] != vars(a):
            raise SystemExit(f"{last.name} was made with other settings: use a new --name")
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"]); scaler.load_state_dict(s["scaler"])
        start, best, history = s["epoch"] + 1, s["best"], s["history"]
        torch.manual_seed(a.seed + start)
        print(f"resuming at epoch {start + 1}", flush=True)

    for epoch in range(start, a.epochs):
        model.train()
        t0, total = time.time(), 0.0
        for i, (x, male, y) in enumerate(train_dl):
            if i >= steps * a.accum:
                break
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                pred = model(x, male.to(device))
            loss = loss_fn(pred.float(), y.to(device))
            scaler.scale(loss / a.accum).backward()
            total += loss.item()
            if (i + 1) % a.accum == 0:
                scaler.step(opt); scaler.update(); sched.step()
                opt.zero_grad(set_to_none=True)
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(train_dl)} {(time.time() - t0) / (i + 1):.3f}s/batch", flush=True)
        train_mae = total / (steps * a.accum) * stats["std"]
        val_mae = float(np.abs(predict(model, val_dl, stats, device) - val_df.boneage.to_numpy()).mean())
        history.append({"epoch": epoch + 1, "train_mae": train_mae, "val_mae": val_mae})
        print(f"epoch {epoch + 1}/{a.epochs} train {train_mae:.2f} val {val_mae:.2f} months "
              f"({time.time() - t0:.0f}s)", flush=True)
        if val_mae < best:
            best = val_mae
            torch.save({"model": model.state_dict(), "size": a.size, "epoch": epoch + 1,
                        "val_mae": val_mae}, best_path)
        tmp = last.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "history": history,
                    "args": vars(a)}, tmp)
        tmp.replace(last)
        pd.DataFrame(history).round(3).to_csv(ROOT / "results" / f"history_{a.name}.csv", index=False)
    print(f"best val MAE {best:.2f} months (baseline {baseline:.2f})")


if __name__ == "__main__":
    main()
