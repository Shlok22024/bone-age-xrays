"""Score a trained checkpoint against the baseline. Use --split test once, at the very end."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from data import PROCESSED, ROOT
from model import BoneAgeNet
from train import load_split, loader, predict


def summarise(df, mean):
    """MAE overall, by sex and by age band. df has boneage, male and pred."""
    err = (df.pred - df.boneage).abs()
    bands = pd.cut(df.boneage, [0, 48, 96, 144, 192, 240])
    return {
        "n": len(df),
        "mae_months": err.mean(),
        "mae_girls": err[df.male == 0].mean(),
        "mae_boys": err[df.male == 1].mean(),
        "baseline_mae": (df.boneage - mean).abs().mean(),
        "median_error": err.median(),
        "p90_error": err.quantile(0.9),
        "mae_by_age": {f"{int(b.left)}-{int(b.right)}": {"n": len(e), "mae": e.mean()}
                       for b, e in err.groupby(bands, observed=True)},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="full")
    p.add_argument("--split", choices=["val", "test"], default="val")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stats = json.loads((PROCESSED / "stats.json").read_text())
    ckpt = torch.load(ROOT / "checkpoints" / f"{a.name}_best.pt", map_location=device, weights_only=True)
    model = BoneAgeNet(pretrained=False).to(device, memory_format=torch.channels_last)
    model.load_state_dict(ckpt["model"])
    df = load_split(a.split)
    df["pred"] = predict(model, loader(df, stats, ckpt["size"], 16, False, 2), stats, device)

    out = summarise(df, stats["mean"])
    text = json.dumps(out, indent=2, default=float)
    (ROOT / "results" / f"metrics_{a.name}_{a.split}.json").write_text(text)
    print(text)
    worst = df.assign(error=df.pred - df.boneage).sort_values("error", key=np.abs, ascending=False)
    print("worst misses:\n" + worst.head(10)[["id", "male", "boneage", "pred", "error"]].round(1).to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 6))
    for male, name, color in [(0, "Girls", "#eb6834"), (1, "Boys", "#2a78d6")]:
        d = df[df.male == male]
        ax.scatter(d.boneage, d.pred, s=10, alpha=0.5, color=color, label=name, linewidths=0)
    ax.plot([0, 240], [0, 240], color="#333333", lw=1)
    ax.set(xlabel="Reference bone age (months)", ylabel="Predicted bone age (months)",
           xlim=(0, 240), ylim=(0, 240), title=f"{a.split} set: MAE {out['mae_months']:.1f} months")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / f"predictions_{a.name}_{a.split}.png", dpi=150)


if __name__ == "__main__":
    main()
