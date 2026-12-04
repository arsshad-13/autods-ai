"""Unit tests for model_training_service helpers, leakage checks, and pipelines."""


import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.services import model_training_service


def test_build_model_pipeline_structure() -> None:
    """Pipeline must contain median SimpleImputer, StandardScaler, and estimator."""
    estimator = RandomForestRegressor(n_estimators=10, random_state=42, n_jobs=1)
    pipe = model_training_service._build_model_pipeline(estimator, "Regression")

    assert isinstance(pipe, Pipeline)
    assert [name for name, _ in pipe.steps] == ["imputer", "scaler", "model"]
    assert isinstance(pipe.named_steps["imputer"], SimpleImputer)
    assert pipe.named_steps["imputer"].strategy == "median"
    assert isinstance(pipe.named_steps["scaler"], StandardScaler)


def test_calculate_metrics_across_tasks() -> None:
    """Verify metric sets for Classification, Regression, and Time Series (with zero MAPE guard)."""
    cls_metrics = model_training_service._calculate_metrics(
        "Classification", pd.Series([0, 1, 0, 1]), np.array([0, 1, 0, 1])
    )
    assert set(cls_metrics.keys()) == {"Accuracy", "Precision", "Recall", "F1 Score"}
    assert cls_metrics["F1 Score"] == 1.0

    reg_metrics = model_training_service._calculate_metrics(
        "Regression", pd.Series([10.0, 20.0, 30.0]), np.array([11.0, 19.0, 30.0])
    )
    assert set(reg_metrics.keys()) == {"MAE", "RMSE", "R2"}
    assert reg_metrics["RMSE"] > 0

    ts_metrics = model_training_service._calculate_metrics(
        "Forecasting", pd.Series([0.0, 10.0, 20.0]), np.array([1.0, 11.0, 21.0])
    )
    assert "MAPE" in ts_metrics
    assert np.isfinite(ts_metrics["MAPE"])

    ts_all_zero = model_training_service._calculate_metrics(
        "Time Series", pd.Series([0.0, 0.0]), np.array([1.0, 2.0])
    )
    assert np.isnan(ts_all_zero["MAPE"])


def test_leakage_checks_detect_issues() -> None:
    """Automated leakage detector flags constant, ID, duplicate, and target-named columns."""
    df = pd.DataFrame(
        {
            "id": list(range(20)),
            "constant_col": [1.0] * 20,
            "approved_score": np.linspace(0, 1, 20),
            "feature_x": np.linspace(10, 20, 20),
            "approved": [0, 1] * 10,
        }
    )
    checks = model_training_service._run_leakage_checks(
        df, "approved", ["id", "constant_col", "approved_score", "feature_x"]
    )
    assert checks["checks_passed"] is False
    assert "constant_col" in checks["constant_columns"]
    assert "id" in checks["high_cardinality_columns"]
    assert "approved_score" in checks["potential_leakage_columns"]


def test_time_series_feature_engineering_and_chronological_split(
    time_series_df: pd.DataFrame,
) -> None:
    """Verify chronological sorting, historical-only lag/rolling features, and split order."""
    shuffled = time_series_df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    dt_col = model_training_service._detect_datetime_column(shuffled)
    assert dt_col == "date"

    enriched, lag_cols, roll_cols = model_training_service._prepare_time_series_features(
        shuffled, dt_col, "revenue", "ds-ts"
    )
    assert pd.to_datetime(enriched["date"]).is_monotonic_increasing
    assert lag_cols == ["revenue_lag_1", "revenue_lag_7", "revenue_lag_14"]
    assert roll_cols == ["revenue_rolling_mean_7", "revenue_rolling_std_7"]

    # Anti-leakage check: rolling_mean_7 at row 7 equals mean of rows 0..6
    expected_mean = enriched["revenue"].iloc[:7].mean()
    assert abs(enriched["revenue_rolling_mean_7"].iloc[7] - expected_mean) < 1e-9

    X = enriched.drop(columns=["date", "revenue"]).select_dtypes(include=[np.number])
    y = enriched["revenue"]
    X_tr, X_te, y_tr, y_te = model_training_service._chronological_split(X, y, test_size=0.2)
    assert len(X_tr) + len(X_te) == len(enriched)
    assert X_tr.index.max() < X_te.index.min()


def test_cross_validation_and_generalization_assessment(
    classification_df: pd.DataFrame,
) -> None:
    """Verify adaptive CV and generalization assessment helper."""
    X = classification_df[["age", "income", "credit_score"]]
    y = (classification_df["approved"] == "Yes").astype(int)
    pipe = model_training_service._build_model_pipeline(
        LogisticRegression(max_iter=1000, random_state=42), "Classification"
    )
    cv_res = model_training_service._run_cross_validation(pipe, X, y, "Classification")
    assert cv_res["cv_score"] is not None
    assert cv_res["n_splits"] >= 2

    overfit, status = model_training_service._assess_generalization("Classification", 0.99, 0.72)
    assert overfit is True
    assert "Overfitting" in status

    good_overfit, good_status = model_training_service._assess_generalization(
        "Classification", 0.94, 0.92
    )
    assert good_overfit is False
    assert good_status == "High Performance"


def test_candidate_names_by_task_type() -> None:
    """Verify candidate algorithm lists for all supported task types."""
    assert model_training_service._get_candidate_names("Classification") == [
        "Logistic Regression",
        "Random Forest",
        "Decision Tree",
    ]
    assert model_training_service._get_candidate_names("Regression") == [
        "Linear Regression",
        "Random Forest Regressor",
        "Decision Tree Regressor",
    ]
    assert model_training_service._get_candidate_names("Forecasting") == [
        "Random Forest Regressor",
        "Decision Tree Regressor",
    ]
