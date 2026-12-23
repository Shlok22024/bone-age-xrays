"""Bone age distribution for boys and girls, plus basic data checks."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import ROOT, image_index, load_labels

COLORS = {"Girls": "#eb6834", "Boys": "#2a78d6"}


def main():
    df, paths = load_labels(), image_index()
    print("rows", len(df), "| images", len(paths), "| labels without image", len(set(df.id) - set(paths)),
          "| duplicate ids", df.id.duplicated().sum(), "| missing values", df.isna().sum().sum())
    print(df.groupby("male").boneage.describe().round(1).to_string())
    bins = np.arange(0, 241, 12)
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, sharey=True)
    for ax, (name, male) in zip(axes, [("Girls", 0), ("Boys", 1)]):
        ages = df[df.male == male].boneage
        ax.hist(ages, bins, color=COLORS[name], edgecolor="white")
        ax.axvline(ages.mean(), color="#333333", lw=1.2, ls="--")
        ax.set_title(f"{name}: {len(ages):,} X-rays, mean {ages.mean():.0f} months (dashed)",
                     loc="left", fontsize=11)
        ax.set_ylabel("X-rays")
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xlabel("Bone age (months)")
    axes[1].set_xticks(np.arange(0, 241, 24))
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "age_distribution.png", dpi=150)


if __name__ == "__main__":
    main()
