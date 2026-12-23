"""Labels, splits, image preprocessing and the PyTorch dataset."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load_labels(raw=RAW):
    """Training labels: id, boneage (months), male (0/1)."""
    df = pd.read_csv(next(Path(raw).rglob("boneage-training-dataset.csv")))
    df["male"] = df["male"].astype(int)
    return df[["id", "boneage", "male"]]


def image_index(raw=RAW):
    """Map image id -> path for the labelled X-rays."""
    return {int(p.stem): p for p in Path(raw).rglob("*.png")
            if "training" in p.parent.name}


def make_splits(df, seed=0):
    """80/10/10 split with the same mix of ages and sexes in each part."""
    strata = (df.boneage // 24).clip(1, 8).astype(str) + "_" + df.male.astype(str)
    train, rest = train_test_split(df.index, test_size=0.2, stratify=strata, random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=strata[rest], random_state=seed)
    out = df.copy()
    out["split"] = "train"
    out.loc[val, "split"] = "val"
    out.loc[test, "split"] = "test"
    return out


def target_stats(df):
    """Mean and std of bone age, from the training split only."""
    train = df[df.split == "train"].boneage
    return float(train.mean()), float(train.std())


def load_hand(path, size=512):
    """Read an X-ray, pad it to a square, then resize, so the hand keeps its shape."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"could not read {path}")
    h, w = img.shape
    s = max(h, w)
    pad = np.zeros((s, s), np.uint8)
    top, left = (s - h) // 2, (s - w) // 2
    pad[top:top + h, left:left + w] = img
    return cv2.resize(pad, (size, size), interpolation=cv2.INTER_AREA)


def _init_worker():
    cv2.setNumThreads(1)


def preprocess(size=512, workers=8):
    """Write splits.csv, stats.json and one uint8 array holding every resized image."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df, paths = load_labels(), image_index()
    missing = sorted(set(df.id) - set(paths))
    if missing:
        raise SystemExit(f"{len(missing)} labelled images are missing, e.g. {missing[:5]}")
    df = make_splits(df).reset_index(drop=True)
    images = np.lib.format.open_memmap(PROCESSED / f"images_{size}.npy", "w+",
                                       np.uint8, (len(df), size, size))
    with ProcessPoolExecutor(workers, initializer=_init_worker) as pool:
        jobs = pool.map(load_hand, [paths[i] for i in df.id], [size] * len(df), chunksize=16)
        for row, img in enumerate(jobs):
            images[row] = img
            if (row + 1) % 2000 == 0:
                print(f"{row + 1}/{len(df)}", flush=True)
    images.flush()
    df.to_csv(PROCESSED / "splits.csv", index_label="row")
    mean, std = target_stats(df)
    (PROCESSED / "stats.json").write_text(json.dumps({"mean": mean, "std": std}))
    print(df.split.value_counts().to_dict(), f"mean {mean:.1f}, std {std:.1f} months")


def augment(img, rng):
    """Small rotation, zoom, shift and brightness/contrast changes."""
    size = img.shape[0]
    m = cv2.getRotationMatrix2D((size / 2, size / 2), rng.uniform(-15, 15), rng.uniform(0.9, 1.1))
    m[:, 2] += rng.uniform(-0.05, 0.05, 2) * size
    img = cv2.warpAffine(img, m, (size, size)).astype(np.float32)
    return np.clip(img * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20), 0, 255)


class HandDataset(torch.utils.data.Dataset):
    """Yields (image, male, normalised age). `df` keeps the row numbers of the image array."""

    def __init__(self, df, images_path, mean, std, train=False):
        self.rows = df["row"].to_numpy()
        self.male = df["male"].to_numpy(np.float32)
        self.target = ((df["boneage"].to_numpy() - mean) / std).astype(np.float32)
        self.images_path, self.train, self.images = str(images_path), train, None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.images is None:  # opened lazily, once per worker process
            cv2.setNumThreads(1)
            self.images = np.load(self.images_path, mmap_mode="r")
        img = np.array(self.images[self.rows[i]])
        if self.train:
            # torch's seed differs per worker and per epoch
            img = augment(img, np.random.default_rng(int(torch.randint(2**31, (1,)))))
        x = torch.from_numpy(img.astype(np.float32) / 255).expand(3, -1, -1)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return x, torch.tensor([self.male[i]]), torch.tensor(self.target[i])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Split the data and cache resized images")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--workers", type=int, default=8)
    preprocess(**vars(p.parse_args()))
