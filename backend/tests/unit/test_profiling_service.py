"""Unit tests for dataset profiling and ML task/target recommendation heuristics."""

from pathlib import Path

import numpy as np
import pandas as pd

from app.services.profiling_service import MlRecommendationEngine, analyze_csv


def test_continuous_regression_target_all_unique_values(tmp_path: Path) -> None:
    """
    Continuous regression datasets where every row has a unique float target
    must recommend Regression with the true target (not Unsupervised or a feature).
    """
    rng = np.random.default_rng(42)
    n_rows = 300
    x1 = rng.normal(50.0, 10.0, size=n_rows)
    x2 = rng.uniform(1.0, 20.0, size=n_rows)
    # Deliberately include 'age_years' to ensure spurious '_y' substring match does not win
    age_years = rng.integers(1, 50, size=n_rows)
    target_vals = np.round(3.5 * x1 - 2.1 * x2 + rng.normal(0.0, 0.75, size=n_rows), 6)
    assert pd.Series(target_vals).nunique() == n_rows

    # Variant 1: Named continuous target column
    df_named = pd.DataFrame(
        {
            "feature_x1": x1,
            "age_years": age_years,
            "feature_x2": x2,
            "target_price": target_vals,
        }
    )
    task, target, confidence, _ = MlRecommendationEngine.infer_task_and_target(
        df=df_named,
        numeric_cols=["feature_x1", "age_years", "feature_x2", "target_price"],
        categorical_cols=[],
        boolean_cols=[],
        datetime_cols=[],
    )
    assert task == "Regression"
    assert target == "target_price"
    assert confidence > 50.0

    # Variant 2: Unnamed continuous target in the last column (no target keyword)
    df_unnamed = pd.DataFrame(
        {
            "area_sqft": x1,
            "age_years": age_years,
            "rooms": x2,
            "house_value": target_vals,
        }
    )
    csv_path = tmp_path / "regression_all_unique.csv"
    df_unnamed.to_csv(csv_path, index=False)
    profile = analyze_csv(str(csv_path))
    rec = profile["ml_recommendation"]
    assert rec["recommended_task"] == "Regression"
    assert rec["recommended_target"] == "house_value"


def test_regression_fixture_selects_price_target(fixtures_dir: Path) -> None:
    """Permanent regression.csv fixture (all 50 prices unique) must infer 'price'."""
    profile = analyze_csv(str(fixtures_dir / "regression.csv"))
    rec = profile["ml_recommendation"]
    assert rec["recommended_task"] == "Regression"
    assert rec["recommended_target"] == "price"


def test_continuous_regression_target_with_repeated_values() -> None:
    """Continuous numeric target with repeated values must recommend Regression."""
    rng = np.random.default_rng(7)
    n_rows = 200
    x1 = rng.normal(0.0, 1.0, size=n_rows)
    x2 = rng.integers(1, 10, size=n_rows)
    # Quantized prices: 40+ unique levels (< n_rows, well above discrete classification cutoff)
    repeated_prices = np.round((100.0 + 25.0 * x1 + 3.0 * x2) / 2.0) * 2.0
    assert 20 <= pd.Series(repeated_prices).nunique() < n_rows

    df = pd.DataFrame({"x1": x1, "x2": x2, "price": repeated_prices})
    task, target, _, _ = MlRecommendationEngine.infer_task_and_target(
        df=df,
        numeric_cols=["x1", "x2", "price"],
        categorical_cols=[],
        boolean_cols=[],
        datetime_cols=[],
    )
    assert task == "Regression"
    assert target == "price"


def test_binary_classification_targets(fixtures_dir: Path) -> None:
    """Binary string and numeric {0, 1} targets must recommend Classification."""
    cls_profile = analyze_csv(str(fixtures_dir / "classification.csv"))
    assert cls_profile["ml_recommendation"]["recommended_task"] == "Classification"
    assert cls_profile["ml_recommendation"]["recommended_target"] == "approved"

    df_num_bin = pd.DataFrame(
        {
            "age": [22, 35, 44, 29, 51, 38, 27, 46, 33, 41],
            "score": [510, 680, 740, 590, 790, 660, 545, 720, 615, 705],
            "default": [1, 0, 0, 1, 0, 0, 1, 0, 1, 0],
        }
    )
    task, target, _, _ = MlRecommendationEngine.infer_task_and_target(
        df=df_num_bin,
        numeric_cols=["age", "score"],
        categorical_cols=[],
        boolean_cols=["default"],
        datetime_cols=[],
    )
    assert task == "Classification"
    assert target == "default"


def test_multiclass_classification_targets() -> None:
    """Categorical and discrete integer multiclass targets must recommend Classification."""
    classes = ["Low", "Medium", "High", "Critical"] * 15
    df_cat = pd.DataFrame(
        {
            "latency_ms": np.linspace(10.0, 500.0, 60),
            "error_rate": np.linspace(0.0, 0.25, 60),
            "risk_class": classes,
        }
    )
    task, target, _, _ = MlRecommendationEngine.infer_task_and_target(
        df=df_cat,
        numeric_cols=["latency_ms", "error_rate"],
        categorical_cols=["risk_class"],
        boolean_cols=[],
        datetime_cols=[],
    )
    assert task == "Classification"
    assert target == "risk_class"

    # Integer multiclass (5 discrete classes across 80 rows)
    df_int = pd.DataFrame(
        {
            "f1": np.linspace(0.0, 10.0, 80),
            "f2": np.linspace(5.0, 15.0, 80),
            "grade_label": [i % 5 for i in range(80)],
        }
    )
    task_int, target_int, _, _ = MlRecommendationEngine.infer_task_and_target(
        df=df_int,
        numeric_cols=["f1", "f2", "grade_label"],
        categorical_cols=[],
        boolean_cols=[],
        datetime_cols=[],
    )
    assert task_int == "Classification"
    assert target_int == "grade_label"


def test_high_cardinality_identifier_columns_are_penalized() -> None:
    """Named IDs, all-unique categoricals, and sequential integer IDs must not be selected."""
    n_rows = 40
    df = pd.DataFrame(
        {
            "feature_val": np.linspace(1.0, 100.0, n_rows),
            "churn": ["Yes" if i % 2 == 0 else "No" for i in range(n_rows)],
            "account_code": [f"ACC-{i:04d}" for i in range(n_rows)],
            "seq_number": list(range(1, n_rows + 1)),
            "customer_id": [f"CUST-{i}" for i in range(n_rows)],
        }
    )
    # Even when identifier columns sit at the end, the supervised target 'churn' wins
    task, target, _, _ = MlRecommendationEngine.infer_task_and_target(
        df=df,
        numeric_cols=["feature_val", "seq_number"],
        categorical_cols=["account_code", "customer_id"],
        boolean_cols=["churn"],
        datetime_cols=[],
    )
    assert task == "Classification"
    assert target == "churn"


def test_dataset_with_no_valid_supervised_target_returns_unsupervised() -> None:
    """Datasets composed only of IDs, constants, unique strings, or seq keys are Unsupervised."""
    n_rows = 30
    df = pd.DataFrame(
        {
            "user_id": [f"U_{i}" for i in range(n_rows)],
            "email_handle": [f"user{i}@example.com" for i in range(n_rows)],
            "constant_flag": [1] * n_rows,
            "row_seq": list(range(100, 100 + n_rows)),
        }
    )
    task, target, _, explanation = MlRecommendationEngine.infer_task_and_target(
        df=df,
        numeric_cols=["constant_flag", "row_seq"],
        categorical_cols=["user_id", "email_handle"],
        boolean_cols=[],
        datetime_cols=[],
    )
    assert task == "Unsupervised"
    assert target is None
    assert explanation["recommended_task"] == "Unsupervised"


def test_time_series_dataset_detection(fixtures_dir: Path) -> None:
    """Sorted datetime index with numeric series must infer Forecasting and valid target."""
    ts_profile = analyze_csv(str(fixtures_dir / "time_series.csv"))
    rec = ts_profile["ml_recommendation"]
    assert rec["recommended_task"] == "Forecasting"
    assert rec["recommended_target"] == "revenue"

    # Multi-numeric time series: identifier columns should not beat target column
    dates = pd.date_range("2025-01-01", periods=20, freq="D")
    df_multi = pd.DataFrame(
        {
            "timestamp": dates,
            "sensor_id": list(range(1, 21)),
            "revenue": np.linspace(100.0, 250.0, 20),
        }
    )
    task, target, _, _ = MlRecommendationEngine.infer_task_and_target(
        df=df_multi,
        numeric_cols=["sensor_id", "revenue"],
        categorical_cols=[],
        boolean_cols=[],
        datetime_cols=["timestamp"],
    )
    assert task == "Forecasting"
    assert target == "revenue"
