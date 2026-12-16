from pathlib import Path
import importlib.util
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("insurance_app", ROOT / "1.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


def test_current_dataset_loads():
    df = app.load_dataset()
    assert len(df) == 1000
    assert set(df["approved"].unique()) == {0, 1}


def test_missing_column_is_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"claim_id": ["X1"], "age": [30]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        app.load_dataset(path)


def test_invalid_target_is_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({
        "claim_id": ["X1", "X2"], "age": [30, 40],
        "claim_amount": [1000, 2000], "accident_type": ["car", "home"],
        "approved": [0, 2],
    }).to_csv(path, index=False)
    with pytest.raises(ValueError):
        app.load_dataset(path)


def test_invalid_age_is_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({
        "claim_id": ["X1", "X2"], "age": [0, 40],
        "claim_amount": [1000, 2000], "accident_type": ["car", "home"],
        "approved": [0, 1],
    }).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Age"):
        app.load_dataset(path)
