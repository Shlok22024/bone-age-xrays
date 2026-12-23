import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evaluate import summarise


def test_summary_in_months():
    df = pd.DataFrame({"boneage": [40, 100, 150], "male": [0, 1, 1], "pred": [50, 100, 144]})
    out = summarise(df, mean=100)
    assert out["mae_months"] == pytest.approx(16 / 3)
    assert out["mae_girls"] == 10 and out["mae_boys"] == 3
    assert out["baseline_mae"] == pytest.approx(110 / 3)
    assert out["mae_by_age"]["0-48"] == {"n": 1, "mae": 10}
