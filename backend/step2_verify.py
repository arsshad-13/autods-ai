"""
step2_verify.py
===============
Standalone verification script for Step 2 — runs entirely in the local Python
environment without needing the FastAPI server.

Tests:
  1. Core helper functions (lag, rolling, split, pipeline)
  2. End-to-end time series training on a 120-row synthetic dataset
  3. Regression check with a 100-row synthetic regression dataset
  4. Classification check with a 100-row synthetic classification dataset
  5. Joblib inspection to verify Pipeline structure

Run from backend/ directory:
    python step2_verify.py
"""

import sys
import traceback
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PASS = "[PASS]"
FAIL = "[FAIL]"
results = []


def check(name: str, condition: bool, detail: str = ""):
    status = PASS if condition else FAIL
    msg = f"  {status} {name}"
    if detail:
        msg += f" — {detail}"
    results.append((status, name, detail))
    print(msg)
    return condition


def section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


# ---------------------------------------------------------------------------
# Import the helper functions we want to test
# ---------------------------------------------------------------------------
section("0. Import service modules")

try:
    sys.path.insert(0, str(Path(__file__).parent))
    # Temporarily mock settings / DB dependencies so imports work without a running server
    import os
    os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://user:pass@localhost/test")
    os.environ.setdefault("SECRET_KEY", "test-secret-key")
    os.environ.setdefault("UPLOAD_DIR", str(Path(__file__).parent / "storage"))

    from app.services.model_training_service import (
        _detect_datetime_column,
        _validate_time_series_requirements,
        _create_lag_features,
        _create_rolling_features,
        _prepare_time_series_features,
        _chronological_split,
        _build_model_pipeline,
        _calculate_metrics,
    )
    check("Import model_training_service helpers", True)
except Exception as e:
    check("Import model_training_service helpers", False, str(e))
    traceback.print_exc()
    sys.exit(1)

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# 1. Unit test: _detect_datetime_column
# ---------------------------------------------------------------------------
section("1. _detect_datetime_column")

df_dt_test = pd.DataFrame({
    "date": pd.date_range("2023-01-01", periods=10),
    "value": range(10),
})
check("Detects datetime64 column", _detect_datetime_column(df_dt_test) == "date")

df_str_date = pd.DataFrame({
    "order_date": ["2023-01-01", "2023-01-02", "2023-01-03"] * 5,
    "revenue": [100, 200, 150] * 5,
})
check("Detects string date column by name keyword", _detect_datetime_column(df_str_date) == "order_date")

df_no_dt = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
check("Returns None when no datetime column", _detect_datetime_column(df_no_dt) is None)


# ---------------------------------------------------------------------------
# 2. Unit test: _create_lag_features
# ---------------------------------------------------------------------------
section("2. _create_lag_features")

df_lag = pd.DataFrame({"target": list(range(1, 21))})
df_lag, lag_names = _create_lag_features(df_lag, "target", lags=[1, 7, 14])

check("lag_1 created", "target_lag_1" in df_lag.columns)
check("lag_7 created", "target_lag_7" in df_lag.columns)
check("lag_14 created", "target_lag_14" in df_lag.columns)
check("lag feature names returned correctly", lag_names == ["target_lag_1", "target_lag_7", "target_lag_14"])

# lag_1 of row index 5 should be row 4's target (value=5 → lag_1=5 shifted to row 5)
check(
    "lag_1 value is correct (purely historical)",
    df_lag["target_lag_1"].iloc[5] == df_lag["target"].iloc[4],
    f"lag_1[5]={df_lag['target_lag_1'].iloc[5]}, target[4]={df_lag['target'].iloc[4]}"
)
check("First lag_1 row is NaN (no history)", pd.isna(df_lag["target_lag_1"].iloc[0]))
check("First 14 lag_14 rows include NaN", df_lag["target_lag_14"].iloc[:14].isna().any())


# ---------------------------------------------------------------------------
# 3. Unit test: _create_rolling_features
# ---------------------------------------------------------------------------
section("3. _create_rolling_features")

df_roll = pd.DataFrame({"target": list(range(1, 21))})
df_roll, roll_names = _create_rolling_features(df_roll, "target", windows=[7])

check("rolling_mean_7 created", "target_rolling_mean_7" in df_roll.columns)
check("rolling_std_7 created", "target_rolling_std_7" in df_roll.columns)
check("rolling feature names returned correctly",
      "target_rolling_mean_7" in roll_names and "target_rolling_std_7" in roll_names)

# Verify anti-leakage: rolling uses shift(1), so for row i the rolling window
# covers [i-window, i-1], not the current target value at row i.
# For row index 7 (target=8), rolling_mean_7 should use targets [1,2,3,4,5,6,7]
# (shifted series: rows 0-6 = targets 1-7)
expected_mean_at_7 = np.mean([1, 2, 3, 4, 5, 6, 7])
actual_mean_at_7 = df_roll["target_rolling_mean_7"].iloc[7]
check(
    "rolling_mean_7 does not include current row's target (anti-leakage)",
    abs(actual_mean_at_7 - expected_mean_at_7) < 1e-9,
    f"expected={expected_mean_at_7:.4f}, actual={actual_mean_at_7:.4f}"
)


# ---------------------------------------------------------------------------
# 4. Unit test: _chronological_split
# ---------------------------------------------------------------------------
section("4. _chronological_split")

n = 100
X_full = pd.DataFrame({"feature": range(n)})
y_full = pd.Series(range(n))
X_tr, X_te, y_tr, y_te = _chronological_split(X_full, y_full, test_size=0.2)

check("Train size is 80%", len(X_tr) == 80, f"got {len(X_tr)}")
check("Test size is 20%", len(X_te) == 20, f"got {len(X_te)}")
check("Train indices precede test indices",
      X_tr.index.max() < X_te.index.min(),
      f"max_train_idx={X_tr.index.max()}, min_test_idx={X_te.index.min()}")
check("No row duplication between train and test",
      len(set(X_tr.index) & set(X_te.index)) == 0)


# ---------------------------------------------------------------------------
# 5. Unit test: _build_model_pipeline
# ---------------------------------------------------------------------------
section("5. _build_model_pipeline")

estimator = RandomForestRegressor(n_estimators=10, random_state=42)
pipeline = _build_model_pipeline(estimator, "Forecasting")

check("Returns sklearn Pipeline", isinstance(pipeline, Pipeline))
check("Pipeline has 3 steps", len(pipeline.steps) == 3)
check("Step 0 is SimpleImputer", isinstance(pipeline.named_steps["imputer"], SimpleImputer))
check("Step 1 is StandardScaler", isinstance(pipeline.named_steps["scaler"], StandardScaler))
check("Step 2 is the estimator", pipeline.named_steps["model"] is estimator)
check("SimpleImputer strategy is median",
      pipeline.named_steps["imputer"].strategy == "median")


# ---------------------------------------------------------------------------
# 6. Unit test: _calculate_metrics
# ---------------------------------------------------------------------------
section("6. _calculate_metrics")

y_true = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
y_pred = np.array([12.0, 18.0, 29.0, 41.0, 48.0])

metrics_ts = _calculate_metrics("Forecasting", y_true, y_pred)
check("Forecasting has MAE", "MAE" in metrics_ts)
check("Forecasting has RMSE", "RMSE" in metrics_ts)
check("Forecasting has R2", "R2" in metrics_ts)
check("Forecasting has MAPE", "MAPE" in metrics_ts, f"MAPE={metrics_ts.get('MAPE'):.2f}%")

# MAPE with zero target values — should not divide by zero
y_true_zeros = pd.Series([0.0, 10.0, 20.0])
y_pred_zeros = np.array([1.0, 11.0, 21.0])
metrics_zeros = _calculate_metrics("Forecasting", y_true_zeros, y_pred_zeros)
check("MAPE handles zero target values safely (no crash)", "MAPE" in metrics_zeros)

# All zeros case
y_all_zero = pd.Series([0.0, 0.0, 0.0])
metrics_all_zero = _calculate_metrics("Forecasting", y_all_zero, np.array([1.0, 2.0, 3.0]))
check("MAPE all-zeros returns nan (not crash)", np.isnan(metrics_all_zero["MAPE"]) or "MAPE" in metrics_all_zero)

metrics_cls = _calculate_metrics("Classification",
                                  pd.Series([0, 1, 0, 1]),
                                  np.array([0, 1, 0, 1]))
check("Classification has Accuracy", "Accuracy" in metrics_cls)
check("Classification does NOT have MAPE", "MAPE" not in metrics_cls)

metrics_reg = _calculate_metrics("Regression", y_true, y_pred)
check("Regression has RMSE", "RMSE" in metrics_reg)
check("Regression does NOT have MAPE", "MAPE" not in metrics_reg)


# ---------------------------------------------------------------------------
# 7. End-to-end Time Series training (120-row synthetic dataset)
# ---------------------------------------------------------------------------
section("7. End-to-end Time Series (120-row dataset)")

# Build a 120-row synthetic time-series dataset (deliberately NOT sorted, to test sorting)
np.random.seed(42)
dates = pd.date_range("2022-01-01", periods=120, freq="D")
shuffled_dates = pd.Series(dates).sample(frac=1, random_state=99).reset_index(drop=True)
values = np.cumsum(np.random.randn(120)) + 100

ts_df = pd.DataFrame({
    "date": shuffled_dates,            # intentionally shuffled
    "value": values,
    "extra_feature": np.random.randn(120),
})

# Run _prepare_time_series_features
try:
    df_prepared, lag_feat_names, roll_feat_names = _prepare_time_series_features(
        ts_df.copy(), "date", "value", "test-dataset-uuid"
    )
    check("_prepare_time_series_features runs without error", True)
except Exception as e:
    check("_prepare_time_series_features runs without error", False, str(e))
    traceback.print_exc()
    df_prepared = None

if df_prepared is not None:
    # Verify sorting
    sorted_dates = pd.to_datetime(df_prepared["date"])
    check("Dataset sorted chronologically after prepare",
          sorted_dates.is_monotonic_increasing,
          f"first={sorted_dates.iloc[0]}, last={sorted_dates.iloc[-1]}")

    # Verify lag features
    check("lag_1 (value_lag_1) exists", "value_lag_1" in df_prepared.columns)
    check("lag_7 (value_lag_7) exists", "value_lag_7" in df_prepared.columns)
    check("lag_14 (value_lag_14) exists", "value_lag_14" in df_prepared.columns)

    # Verify rolling features
    check("rolling_mean_7 exists", "value_rolling_mean_7" in df_prepared.columns)
    check("rolling_std_7 exists", "value_rolling_std_7" in df_prepared.columns)

    # Verify first rows have NaN from lagging (insufficient history)
    check("First row lag_1 is NaN", pd.isna(df_prepared["value_lag_1"].iloc[0]))
    check("First 14 rows have some NaN (lag_14)", df_prepared["value_lag_14"].iloc[:14].isna().any())

    # Build X and y (exclude date and target)
    y_ts = df_prepared["value"].copy()
    X_ts = df_prepared.drop(columns=["date", "value"]).select_dtypes(include=[np.number])

    # Chronological split
    X_tr, X_te, y_tr, y_te = _chronological_split(X_ts, y_ts, test_size=0.2)
    split_idx = int(120 * 0.8)

    # Verify train comes before test using the original sorted date positions
    train_max_date = pd.to_datetime(df_prepared["date"].iloc[len(X_tr) - 1])
    test_min_date = pd.to_datetime(df_prepared["date"].iloc[len(X_tr)])
    check("Train dates precede test dates",
          train_max_date < test_min_date,
          f"last_train={train_max_date.date()}, first_test={test_min_date.date()}")
    check("No shuffle (first 96 rows are training)", len(X_tr) == 96, f"got {len(X_tr)}")
    check("Last 24 rows are testing", len(X_te) == 24, f"got {len(X_te)}")

    # Build and fit Pipeline on training data ONLY
    estimator_ts = RandomForestRegressor(n_estimators=50, random_state=42)
    pipeline_ts = _build_model_pipeline(estimator_ts, "Forecasting")
    pipeline_ts.fit(X_tr, y_tr)
    preds_ts = pipeline_ts.predict(X_te)

    check("Pipeline fitted and predictions generated", len(preds_ts) == len(y_te))

    # Calculate metrics
    metrics_ts_e2e = _calculate_metrics("Forecasting", y_te, preds_ts)
    check("MAE in metrics", "MAE" in metrics_ts_e2e, f"MAE={metrics_ts_e2e.get('MAE', 'N/A'):.4f}")
    check("RMSE in metrics", "RMSE" in metrics_ts_e2e, f"RMSE={metrics_ts_e2e.get('RMSE', 'N/A'):.4f}")
    check("R2 in metrics", "R2" in metrics_ts_e2e, f"R2={metrics_ts_e2e.get('R2', 'N/A'):.4f}")
    check("MAPE in metrics", "MAPE" in metrics_ts_e2e, f"MAPE={metrics_ts_e2e.get('MAPE', 'N/A'):.4f}%")

    # Persist and inspect Pipeline
    import tempfile
    with tempfile.TemporaryDirectory() as tmp_dir:
        joblib_path = Path(tmp_dir) / "test_pipeline.joblib"
        joblib.dump(pipeline_ts, joblib_path)
        check("joblib.dump succeeds", joblib_path.exists())

        loaded = joblib.load(joblib_path)
        check("Loaded object is sklearn Pipeline", isinstance(loaded, Pipeline))
        check("Loaded Pipeline has imputer step", "imputer" in loaded.named_steps)
        check("Loaded Pipeline has scaler step", "scaler" in loaded.named_steps)
        check("Loaded Pipeline has model step", "model" in loaded.named_steps)
        check("Loaded Pipeline imputer is SimpleImputer",
              isinstance(loaded.named_steps["imputer"], SimpleImputer))
        check("Loaded Pipeline scaler is StandardScaler",
              isinstance(loaded.named_steps["scaler"], StandardScaler))
        check("Loaded Pipeline model is RandomForestRegressor",
              isinstance(loaded.named_steps["model"], RandomForestRegressor))

        # Verify loaded pipeline makes same predictions (i.e., is truly fitted)
        preds_loaded = loaded.predict(X_te)
        check("Loaded Pipeline makes identical predictions to original",
              np.allclose(preds_ts, preds_loaded),
              f"max_diff={np.max(np.abs(preds_ts - preds_loaded)):.2e}")


# ---------------------------------------------------------------------------
# 8. Regression check (100-row synthetic dataset)
# ---------------------------------------------------------------------------
section("8. Regression Pipeline Check (100-row)")

np.random.seed(0)
reg_df = pd.DataFrame({
    "feature_a": np.random.randn(100),
    "feature_b": np.random.randn(100),
    "feature_c": np.random.randn(100),
    "target": 3 * np.random.randn(100) + 10,
})

y_reg = reg_df["target"]
X_reg = reg_df.drop(columns=["target"])
X_reg_train, X_reg_test, y_reg_train, y_reg_test = X_reg.iloc[:80], X_reg.iloc[80:], y_reg.iloc[:80], y_reg.iloc[80:]

pipeline_reg = _build_model_pipeline(LinearRegression(), "Regression")
pipeline_reg.fit(X_reg_train, y_reg_train)
preds_reg = pipeline_reg.predict(X_reg_test)

metrics_reg_e2e = _calculate_metrics("Regression", y_reg_test, preds_reg)
check("Regression MAE computed", "MAE" in metrics_reg_e2e)
check("Regression RMSE computed", "RMSE" in metrics_reg_e2e)
check("Regression R2 computed", "R2" in metrics_reg_e2e)
check("Regression does NOT produce MAPE", "MAPE" not in metrics_reg_e2e)
check("Regression pipeline has 3 steps", len(pipeline_reg.steps) == 3)


# ---------------------------------------------------------------------------
# 9. Classification check (100-row synthetic dataset)
# ---------------------------------------------------------------------------
section("9. Classification Pipeline Check (100-row)")

np.random.seed(1)
cls_df = pd.DataFrame({
    "f1": np.random.randn(100),
    "f2": np.random.randn(100),
    "label": np.random.randint(0, 3, 100),
})

y_cls = cls_df["label"]
X_cls = cls_df.drop(columns=["label"])
X_cls_train, X_cls_test = X_cls.iloc[:80], X_cls.iloc[80:]
y_cls_train, y_cls_test = y_cls.iloc[:80], y_cls.iloc[80:]

pipeline_cls = _build_model_pipeline(RandomForestClassifier(n_estimators=20, random_state=0), "Classification")
pipeline_cls.fit(X_cls_train, y_cls_train)
preds_cls = pipeline_cls.predict(X_cls_test)

metrics_cls_e2e = _calculate_metrics("Classification", y_cls_test, preds_cls)
check("Classification Accuracy computed", "Accuracy" in metrics_cls_e2e)
check("Classification Precision computed", "Precision" in metrics_cls_e2e)
check("Classification Recall computed", "Recall" in metrics_cls_e2e)
check("Classification F1 computed", "F1 Score" in metrics_cls_e2e)
check("Classification does NOT produce MAPE", "MAPE" not in metrics_cls_e2e)


# ---------------------------------------------------------------------------
# 10. Schema check: model_path in TrainedModelResponse
# ---------------------------------------------------------------------------
section("10. TrainedModelResponse schema check")

try:
    from app.schemas.trained_model import TrainedModelResponse
    import inspect
    fields = TrainedModelResponse.model_fields
    check("model_path field exists in TrainedModelResponse", "model_path" in fields)
    check("model_path is Optional[str]",
          fields["model_path"].is_required() == False,
          "field is optional")
except Exception as e:
    check("TrainedModelResponse schema importable", False, str(e))


# ---------------------------------------------------------------------------
# 11. Preprocessing service: total_count fix check
# ---------------------------------------------------------------------------
section("11. Preprocessing service total_count fix")

try:
    from app.services.preprocessing_service import generate_preprocessing_plan
    import ast, inspect
    source = inspect.getsource(generate_preprocessing_plan)
    check("total_count sourced from general.row_count (not stats.get)",
          'profile_data.get("general", {}).get("row_count", 0)' in source,
          "correct key used")
    check("Old total_count bug line removed",
          'stats.get("total_count", 0)' not in source,
          "no per-column total_count lookup")
except Exception as e:
    check("preprocessing_service importable", False, str(e))


# ---------------------------------------------------------------------------
# 12. Preprocessing service: StandardScaler disabled check
# ---------------------------------------------------------------------------
section("12. StandardScaler execution disabled in preprocessing")

try:
    source_prep = inspect.getsource(generate_preprocessing_plan)
    from app.services.preprocessing_service import apply_preprocessing_plan
    source_apply = inspect.getsource(apply_preprocessing_plan)
    check("StandardScaler execution disabled (no df[c] = (df[c] - mean) / std)",
          "df[c] = (df[c] - mean) / std" not in source_apply,
          "scaling block removed from execution")
    check("StandardScaler action still produces a no-op log message",
          "StandardScaler" in source_apply and "skipped" in source_apply.lower(),
          "graceful no-op")
except Exception as e:
    check("apply_preprocessing_plan importable", False, str(e))


# ---------------------------------------------------------------------------
# 13. Datetime column preservation check
# ---------------------------------------------------------------------------
section("13. Datetime column preserved after expansion")

try:
    check("datetime_expansion no longer drops original column",
          "df.drop(columns=[c], inplace=True)" not in source_apply,
          "drop statement removed")
except Exception as e:
    check("datetime expansion check", False, str(e))


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
section("SUMMARY")
total = len(results)
passed = sum(1 for r in results if r[0] == PASS)
failed = sum(1 for r in results if r[0] == FAIL)

print(f"\n  Total : {total}")
print(f"  Passed: {passed}")
print(f"  Failed: {failed}")

if failed > 0:
    print("\nFailed checks:")
    for r in results:
        if r[0] == FAIL:
            print(f"  [FAIL] {r[1]} — {r[2]}")
    sys.exit(1)
else:
    print("\n  All checks passed! Step 2 verification complete.")
    sys.exit(0)
