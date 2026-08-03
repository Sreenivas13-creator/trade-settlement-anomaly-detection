import os
import sys
from contextlib import contextmanager

import pandas as pd

try:
    import pytest
    HAS_PYTEST = True
except ImportError:
    HAS_PYTEST = False

    @contextmanager
    def _assert_raises(exc_type):
        try:
            yield
        except exc_type:
            return
        else:
            raise AssertionError(f"Expected {exc_type.__name__} to be raised")

    class _PytestShim:
        @staticmethod
        def raises(exc_type):
            return _assert_raises(exc_type)

    pytest = _PytestShim()

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from preprocess import validate_data, engineer_features, REQUIRED_COLUMNS
from utils import generate_sample_data


def test_generate_sample_data_shape():
    df = generate_sample_data(n_rows=500, anomaly_fraction=0.05, seed=1)
    assert len(df) == 500
    assert set(REQUIRED_COLUMNS).issubset(set(df.columns))
    assert df["is_anomaly"].sum() == int(500 * 0.05)


def test_validate_data_drops_invalid_rows():
    df = generate_sample_data(n_rows=200, seed=2)
    # inject an invalid row (negative trade amount)
    df.loc[0, "trade_amount"] = -100
    validated = validate_data(df)
    assert len(validated) == len(df) - 1
    assert (validated["trade_amount"] > 0).all()


def test_validate_data_raises_on_missing_columns():
    df = generate_sample_data(n_rows=50, seed=3)
    df = df.drop(columns=["counterparty_score"])
    with pytest.raises(ValueError):
        validate_data(df)


def test_engineer_features_output_shape():
    df = generate_sample_data(n_rows=300, seed=4)
    df = validate_data(df)
    df_out, X, scaler = engineer_features(df)
    assert X.shape[0] == len(df_out)
    assert X.shape[1] == 6
    # StandardScaler output should be roughly zero-mean
    assert abs(X.mean()) < 0.5


if __name__ == "__main__":
    import traceback
    tests = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    passed, failed = 0, 0
    for t in tests:
        try:
            t()
            print(f"PASSED: {t.__name__}")
            passed += 1
        except Exception:
            print(f"FAILED: {t.__name__}")
            traceback.print_exc()
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
