import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import HandDataset, augment, load_hand, make_splits, target_stats
from model import BoneAgeNet


def labels(n=2000):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"id": np.arange(n), "boneage": rng.integers(1, 229, n), "male": rng.integers(0, 2, n)})


def test_padding_keeps_proportions(tmp_path):
    img = np.zeros((400, 200), np.uint8)
    img[150:250, 50:150] = 255  # a square must stay square
    cv2.imwrite(str(tmp_path / "a.png"), img)
    out = load_hand(tmp_path / "a.png", 100)
    ys, xs = np.where(out > 127)
    assert out.shape == (100, 100)
    assert np.ptp(ys) == np.ptp(xs)


def test_splits_are_disjoint_and_balanced():
    df = make_splits(labels())
    assert df.split.value_counts().to_dict() == {"train": 1600, "val": 200, "test": 200}
    assert df.id.is_unique
    assert df.groupby("split").male.mean().std() < 0.02
    assert df.split.equals(make_splits(labels()).split)


def test_target_stats_ignore_val_and_test():
    df = make_splits(labels())
    before = target_stats(df)
    df.loc[df.split != "train", "boneage"] = 9999
    assert target_stats(df) == before


def test_dataset_and_augment(tmp_path):
    np.save(tmp_path / "i.npy", np.full((3, 64, 64), 100, np.uint8))
    df = pd.DataFrame({"row": [2, 0], "boneage": [120, 60], "male": [1, 0]})
    x, male, y = HandDataset(df, tmp_path / "i.npy", 120, 40, train=True)[0]
    assert x.shape == (3, 64, 64) and male.shape == (1,) and y.item() == 0
    out = augment(np.full((64, 64), 250, np.uint8), np.random.default_rng(0))
    assert out.min() >= 0 and out.max() <= 255


def test_model_uses_sex():
    torch.manual_seed(0)
    model = BoneAgeNet(pretrained=False).eval()
    x = torch.rand(2, 3, 64, 64)
    girls, boys = model(x, torch.zeros(2, 1)), model(x, torch.ones(2, 1))
    assert girls.shape == (2,)
    assert not torch.allclose(girls, boys)
