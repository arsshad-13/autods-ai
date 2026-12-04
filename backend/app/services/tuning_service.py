"""
tuning_service.py
=================
Phase 7 - Optuna Hyperparameter Optimization for AutoDS AI.

Architecture
------------
Baseline Training (model_training_service.py)
    -> all candidate models trained with default params
Optuna Tuning (this service)
    -> triggered by POST /datasets/{uuid}/models/{model_uuid}/tune
    -> Loads cleaned dataset
    -> Recreates the identical leakage-safe train/test split
    -> Defines algorithm-specific search space
    -> Runs N trials, each trial:
         - Builds Pipeline(Imputer -> Scaler -> Estimator)
         - Evaluates fold-by-fold using CV on X_train ONLY
         - Reports intermediate fold scores to Optuna pruner
         - Never touches X_test / holdout
    -> Selects best hyperparameters from COMPLETE trial results
    -> Trains final Pipeline on full X_train with best params
    -> Evaluates final model on holdout X_test
    -> Overwrites the model record if improvement is detected

Leakage prevention
------------------
- pipeline.fit() called ONLY on X_train inside every trial.
- CV receives only X_train, y_train.
- X_test is used exactly once - for final holdout evaluation only.
- Imputer/Scaler statistics are re-learned per fold inside CV.

Progress & Storage
------------------
Optuna progress and summary metadata are stored in TrainedModel.metadata_info (JSONB).
Thread-safe live progress updates are marshalled from the worker thread to an
asyncio.Queue on the main event loop and persisted sequentially by a single
async consumer using short-lived AsyncSession instances.
"""

import asyncio
import logging
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from uuid import UUID

import joblib
import numpy as np
import optuna
import pandas as pd
from fastapi import HTTPException
from fastapi import status as http_status
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import f1_score, mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.models.dataset_preprocessing import DatasetPreprocessing
from app.models.trained_model import TrainedModel
from app.schemas.tuning import TuningProgressResponse
from app.services.model_training_service import (
    _build_model_pipeline,
    _calculate_comprehensive_evaluation,
    _get_models_dir,
    get_model,
)

logger = logging.getLogger(__name__)
settings = get_settings()

# Default Optuna trial budget per model.
DEFAULT_N_TRIALS = 30

# Minimum interval between intermediate progress DB writes (seconds).
_PROGRESS_WRITE_INTERVAL_SECONDS = 0.4

# Suppress Optuna's per-trial INFO/WARNING spam.
optuna.logging.set_verbosity(optuna.logging.WARNING)


def get_effective_n_trials(algorithm: str, n_trials: int) -> int:
    """Return the effective number of trials for an algorithm."""
    if algorithm == "Linear Regression":
        return 1
    return n_trials


def _sanitize_float(value: Optional[float], digits: Optional[int] = None) -> Optional[float]:
    """Convert NaN/Inf floats to None for safe PostgreSQL JSONB persistence."""
    if value is None:
        return None
    fval = float(value)
    if math.isnan(fval) or math.isinf(fval):
        return None
    return round(fval, digits) if digits is not None else fval


def _sanitize_for_json(value: Any) -> Any:
    """Recursively sanitize dicts/lists/numpy scalars for PostgreSQL JSONB."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return _sanitize_float(float(value))
    if isinstance(value, np.ndarray):
        return [_sanitize_for_json(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(v) for v in value]
    return value


def build_initial_tuning_metadata(
    existing_meta: Optional[Dict[str, Any]],
    algorithm: str,
    n_trials: int,
    status: str = "QUEUED",
) -> Dict[str, Any]:
    """Build clean initial metadata_info fields when queuing or starting a tuning job."""
    effective_trials = get_effective_n_trials(algorithm, n_trials)
    meta = dict(existing_meta or {})
    meta.update(
        {
            "tuning_status": status,
            "tuning_n_trials": effective_trials,
            "tuning_completed_trials": 0,
            "tuning_total_trials": effective_trials,
            "tuning_current_trial": None,
            "tuning_current_trial_score": None,
            "tuning_current_trial_state": None,
            "tuning_best_trial": None,
            "tuning_best_score": None,
            "tuning_best_params": None,
            "tuning_elapsed_seconds": 0.0,
            "tuning_estimated_remaining_seconds": None,
            "tuning_progress_pct": 0.0,
            "tuning_trial_counts": {"complete": 0, "pruned": 0, "fail": 0},
            "tuning_duration": None,
            "tuning_improved": None,
            "tuning_baseline_score": None,
            "tuning_tuned_score": None,
            "tuning_all_trials": None,
            "tuning_error": None,
        }
    )
    return meta


# ---------------------------------------------------------------------------
# Search-space definitions - one function per algorithm family
# ---------------------------------------------------------------------------


def _suggest_logistic_regression(trial: optuna.Trial) -> LogisticRegression:
    """
    Search space for Logistic Regression.
    Solver/penalty pairs constrained to valid sklearn combinations.
    """
    solver = trial.suggest_categorical("solver", ["lbfgs", "saga", "liblinear"])

    if solver == "lbfgs":
        penalty = trial.suggest_categorical("penalty_lbfgs", ["l2", None])
    elif solver == "saga":
        penalty = trial.suggest_categorical("penalty_saga", ["l1", "l2", None])
    else:  # liblinear
        penalty = trial.suggest_categorical("penalty_liblinear", ["l1", "l2"])

    c_val = trial.suggest_float("C", 1e-3, 100.0, log=True)
    max_iter = trial.suggest_int("max_iter", 200, 2000, step=200)

    params: Dict[str, Any] = {
        "solver": solver,
        "penalty": penalty,
        "C": c_val,
        "max_iter": max_iter,
        "random_state": 42,
    }

    return LogisticRegression(**params)


def _suggest_decision_tree_classifier(trial: optuna.Trial) -> DecisionTreeClassifier:
    """Search space for Decision Tree Classifier."""
    return DecisionTreeClassifier(
        max_depth=trial.suggest_int("max_depth", 2, 20),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
        criterion=trial.suggest_categorical("dt_criterion", ["gini", "entropy"]),
        random_state=42,
    )


def _suggest_random_forest_classifier(trial: optuna.Trial) -> RandomForestClassifier:
    """
    Search space for Random Forest Classifier.
    Uses n_jobs=1 for controlled parallelism and bounded tree count/feature subsets.
    """
    return RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 50, 200, step=50),
        max_depth=trial.suggest_int("max_depth", 3, 20),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
        criterion=trial.suggest_categorical("rf_criterion", ["gini", "entropy"]),
        random_state=42,
        n_jobs=1,
    )


def _suggest_decision_tree_regressor(trial: optuna.Trial) -> DecisionTreeRegressor:
    """Search space for Decision Tree Regressor."""
    return DecisionTreeRegressor(
        max_depth=trial.suggest_int("max_depth", 2, 20),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
        criterion="squared_error",
        random_state=42,
    )


def _suggest_random_forest_regressor(trial: optuna.Trial) -> RandomForestRegressor:
    """
    Search space for Random Forest Regressor.
    Uses n_jobs=1 for controlled parallelism and avoids max_features=None (full bagging)
    which scales poorly on continuous regression targets.
    """
    return RandomForestRegressor(
        n_estimators=trial.suggest_int("n_estimators", 50, 200, step=50),
        max_depth=trial.suggest_int("max_depth", 3, 20),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
        criterion="squared_error",
        random_state=42,
        n_jobs=1,
    )


def _suggest_linear_regression(_trial: optuna.Trial) -> LinearRegression:
    """
    LinearRegression has no meaningful hyperparameters to tune.
    Returns a fixed instance; study will run 1 trial.
    """
    return LinearRegression()


# Map algorithm name -> suggester function
_SUGGESTER_MAP: Dict[str, Any] = {
    "Logistic Regression": _suggest_logistic_regression,
    "Decision Tree": _suggest_decision_tree_classifier,
    "Random Forest": _suggest_random_forest_classifier,
    "Linear Regression": _suggest_linear_regression,
    "Decision Tree Regressor": _suggest_decision_tree_regressor,
    "Random Forest Regressor": _suggest_random_forest_regressor,
}


# ---------------------------------------------------------------------------
# Objective factory
# ---------------------------------------------------------------------------


def _build_objective(
    algorithm: str,
    task_type: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_uuid: str = "unknown",
) -> Any:
    """
    Returns a callable objective(trial) for the given algorithm.

    CRITICAL: X_test is never passed here. The objective evaluates ONLY on
    X_train / y_train via cross-validation to prevent leakage.
    """
    suggester = _SUGGESTER_MAP.get(algorithm)
    if suggester is None:
        raise ValueError(f"No Optuna search space defined for algorithm: '{algorithm}'")

    n_train = len(X_train)

    def objective(trial: optuna.Trial) -> float:
        trial_num = trial.number + 1
        try:
            estimator = suggester(trial)
            pipeline = _build_model_pipeline(estimator, task_type)

            if task_type == "Classification":
                min_class_count = int(y_train.value_counts().min())
                if min_class_count < 2:
                    pipeline.fit(X_train, y_train)
                    preds = pipeline.predict(X_train)
                    return float(f1_score(y_train, preds, average="weighted", zero_division=0))

                n_splits = min(5, max(2, min_class_count))
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                fold_scores: List[float] = []
                for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
                    fold_pipeline = clone(pipeline)
                    fold_pipeline.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
                    val_preds = fold_pipeline.predict(X_train.iloc[val_idx])
                    fold_score = float(
                        f1_score(
                            y_train.iloc[val_idx],
                            val_preds,
                            average="weighted",
                            zero_division=0,
                        )
                    )
                    fold_scores.append(fold_score)
                    running_mean = float(np.mean(fold_scores))
                    trial.report(running_mean, step=fold_idx)
                    if trial.should_prune():
                        logger.info(
                            "Optuna trial pruned: model_uuid=%s trial=%d "
                            "step=%d running_score=%.6f",
                            model_uuid,
                            trial_num,
                            fold_idx + 1,
                            running_mean,
                        )
                        raise optuna.TrialPruned()
                return float(np.mean(fold_scores))

            # Regression
            n_splits = min(5, max(2, n_train // 6))
            if n_splits < 2:
                pipeline.fit(X_train, y_train)
                preds = pipeline.predict(X_train)
                return -float(np.sqrt(mean_squared_error(y_train, preds)))

            cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
            fold_scores = []
            for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
                fold_pipeline = clone(pipeline)
                fold_pipeline.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
                val_preds = fold_pipeline.predict(X_train.iloc[val_idx])
                fold_score = -float(np.sqrt(mean_squared_error(y_train.iloc[val_idx], val_preds)))
                fold_scores.append(fold_score)
                running_mean = float(np.mean(fold_scores))
                trial.report(running_mean, step=fold_idx)
                if trial.should_prune():
                    logger.info(
                        "Optuna trial pruned: model_uuid=%s trial=%d step=%d running_score=%.6f",
                        model_uuid,
                        trial_num,
                        fold_idx + 1,
                        running_mean,
                    )
                    raise optuna.TrialPruned()
            return float(np.mean(fold_scores))  # negative RMSE; study direction = maximize
        except optuna.TrialPruned:
            raise
        except Exception as exc:
            logger.warning(
                "Optuna trial failed: model_uuid=%s trial=%d error_type=%s error=%s",
                model_uuid,
                trial_num,
                type(exc).__name__,
                str(exc)[:160],
            )
            raise

    return objective


# ---------------------------------------------------------------------------
# Split reconstruction helper
# ---------------------------------------------------------------------------


def _reconstruct_split(
    df: pd.DataFrame,
    target_column: str,
    task_type: str,
    metadata_info: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Recreate the exact same train/test split as baseline training.
    Uses random_state=42 and the same stratify decision stored in metadata_info.
    Guarantees Optuna never sees holdout data.
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in cleaned dataset.")

    df = df.dropna(subset=[target_column]).copy()

    # Encode target identically to model_training_service
    if task_type == "Classification":
        y_raw = df[target_column]
        if y_raw.dtype == object or str(y_raw.dtype) == "category":
            y = y_raw.astype("category").cat.codes
        else:
            y = pd.to_numeric(y_raw, errors="coerce")
    else:
        y = pd.to_numeric(df[target_column], errors="coerce")

    valid_mask = y.notna()
    df = df.loc[valid_mask].copy()
    y = y.loc[valid_mask]

    X = df.drop(columns=[target_column])
    X = X.select_dtypes(include=[np.number])

    if X.empty:
        raise ValueError("No numeric features available after column filtering.")

    was_stratified = metadata_info.get("stratified", False)

    if task_type == "Classification" and was_stratified:
        min_class = int(y.value_counts().min())
        if min_class >= 2:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Build estimator from best params dict
# ---------------------------------------------------------------------------


def _build_estimator_from_params(algorithm: str, params: Dict[str, Any]) -> Any:
    """Instantiate a concrete sklearn estimator from the best hyperparameter dict."""
    if algorithm == "Logistic Regression":
        clean: Dict[str, Any] = {
            "solver": params.get("solver", "lbfgs"),
            "penalty": params.get("penalty"),
            "C": params.get("C", 1.0),
            "max_iter": params.get("max_iter", 1000),
            "random_state": 42,
        }
        if clean.get("penalty") == "elasticnet":
            clean["l1_ratio"] = params.get("l1_ratio", 0.5)
        return LogisticRegression(**clean)

    if algorithm == "Decision Tree":
        return DecisionTreeClassifier(
            max_depth=params.get("max_depth", 5),
            min_samples_split=params.get("min_samples_split", 2),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            criterion=params.get("criterion", "gini"),
            random_state=42,
        )

    if algorithm == "Random Forest":
        return RandomForestClassifier(
            n_estimators=params.get("n_estimators", 100),
            max_depth=params.get("max_depth"),
            min_samples_split=params.get("min_samples_split", 2),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            max_features=params.get("max_features", "sqrt"),
            criterion=params.get("criterion", "gini"),
            random_state=42,
            n_jobs=1,
        )

    if algorithm == "Linear Regression":
        return LinearRegression()

    if algorithm == "Decision Tree Regressor":
        criterion = params.get("criterion", "squared_error")
        if criterion == "friedman_mse":
            criterion = "squared_error"
        return DecisionTreeRegressor(
            max_depth=params.get("max_depth", 5),
            min_samples_split=params.get("min_samples_split", 2),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            criterion=criterion,
            random_state=42,
        )

    if algorithm == "Random Forest Regressor":
        criterion = params.get("criterion", "squared_error")
        if criterion == "friedman_mse":
            criterion = "squared_error"
        return RandomForestRegressor(
            n_estimators=params.get("n_estimators", 100),
            max_depth=params.get("max_depth"),
            min_samples_split=params.get("min_samples_split", 2),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            max_features=params.get("max_features", "sqrt"),
            criterion=criterion,
            random_state=42,
            n_jobs=1,
        )

    raise ValueError(f"Unknown algorithm for estimator construction: '{algorithm}'")


# ---------------------------------------------------------------------------
# Clean Optuna trial params (normalise solver/penalty keys for LR)
# ---------------------------------------------------------------------------


def _clean_best_params(raw_params: Dict[str, Any], algorithm: str) -> Dict[str, Any]:
    """
    Normalise Optuna parameters into standard scikit-learn parameter names:
      - LR: extracts penalty from solver-specific key (including None)
      - Tree/Forest: extracts criterion from algorithm-specific key
    """
    cleaned: Dict[str, Any] = {}
    has_penalty = False
    penalty: Any = None
    criterion: Any = None

    for k, v in raw_params.items():
        if k.startswith("penalty_"):
            has_penalty = True
            penalty = v
        elif k.endswith("_criterion"):
            criterion = v
        else:
            cleaned[k] = v

    if algorithm == "Logistic Regression" and has_penalty:
        cleaned["penalty"] = penalty
    if criterion is not None:
        # ``friedman_mse`` is deprecated in newer scikit-learn releases.
        # Normalize legacy Optuna trials / persisted parameters to the
        # canonical equivalent so older tuning records remain loadable.
        if (
            algorithm in ("Decision Tree Regressor", "Random Forest Regressor")
            and criterion == "friedman_mse"
        ):
            criterion = "squared_error"

        cleaned["criterion"] = criterion

    return cleaned


# ---------------------------------------------------------------------------
# Improvement check
# ---------------------------------------------------------------------------


def _is_improved(
    task_type: str,
    baseline_metrics: Dict[str, Any],
    tuned_metrics: Dict[str, Any],
) -> bool:
    """
    True if the tuned model is strictly better than the baseline on the
    primary selection metric. A small epsilon prevents meaningless updates.
    """
    epsilon = 1e-4

    if task_type == "Classification":
        baseline_f1 = float(baseline_metrics.get("F1 Score", 0.0))
        tuned_f1 = float(tuned_metrics.get("F1 Score", 0.0))
        return (tuned_f1 - baseline_f1) > epsilon

    baseline_rmse = float(baseline_metrics.get("RMSE", float("inf")))
    tuned_rmse = float(tuned_metrics.get("RMSE", float("inf")))
    return (baseline_rmse - tuned_rmse) > epsilon


# ---------------------------------------------------------------------------
# Public: validate_model_for_tuning
# ---------------------------------------------------------------------------


async def validate_model_for_tuning(
    dataset_uuid: UUID,
    model_uuid: UUID,
    user_id: int,
    db: AsyncSession,
) -> TrainedModel:
    """
    Validate that a model can be tuned:
      - Owned by the requesting user.
      - Belongs to the specified dataset.
      - Has COMPLETED status.
      - Is not a Time Series / Forecasting model.
      - Has a defined search space.
      - Is not already being tuned.

    Returns the TrainedModel record. Raises HTTPException on failure.
    """
    model = await get_model(dataset_uuid, model_uuid, user_id, db)

    if model.status != "COMPLETED":
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Model must have COMPLETED status before tuning. "
                f"Current status: {model.status}."
            ),
        )

    if model.task_type in ["Forecasting", "Time Series"]:
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST,
            detail="Hyperparameter tuning is not supported for Time Series / Forecasting models.",
        )

    if model.algorithm not in _SUGGESTER_MAP:
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST,
            detail=f"No Optuna search space defined for algorithm '{model.algorithm}'.",
        )

    current_tuning = (model.metadata_info or {}).get("tuning_status")
    if current_tuning in ("QUEUED", "RUNNING"):
        raise HTTPException(
            status_code=http_status.HTTP_409_CONFLICT,
            detail="Tuning is already in progress for this model. Wait for it to complete.",
        )

    return model


# ---------------------------------------------------------------------------
# Public: get_tuning_progress
# ---------------------------------------------------------------------------


async def get_tuning_progress(
    dataset_uuid: UUID,
    model_uuid: UUID,
    user_id: int,
    db: AsyncSession,
) -> TuningProgressResponse:
    """
    Return consistent tuning progress for a trained model owned by the user.
    Reads persisted fields directly from TrainedModel.metadata_info.
    """
    model = await get_model(dataset_uuid, model_uuid, user_id, db)
    meta = dict(model.metadata_info or {})

    tuning_status = str(meta.get("tuning_status") or "NOT_STARTED")
    total_trials = int(meta.get("tuning_total_trials") or meta.get("tuning_n_trials") or 0)
    completed_trials = int(meta.get("tuning_completed_trials") or 0)

    if tuning_status == "COMPLETED" and total_trials > 0 and completed_trials == 0:
        completed_trials = total_trials

    raw_pct = meta.get("tuning_progress_pct")
    if raw_pct is not None:
        progress_pct = float(raw_pct)
    elif total_trials > 0:
        progress_pct = round(min(100.0, (completed_trials / total_trials) * 100.0), 1)
    else:
        progress_pct = 0.0

    elapsed_seconds = meta.get("tuning_elapsed_seconds")
    if elapsed_seconds is None and meta.get("tuning_duration") is not None:
        elapsed_seconds = meta.get("tuning_duration")

    trial_counts = meta.get("tuning_trial_counts") or {
        "complete": 0,
        "pruned": 0,
        "fail": 0,
    }

    return TuningProgressResponse(
        model_uuid=str(model.uuid),
        dataset_uuid=str(dataset_uuid),
        algorithm=str(model.algorithm),
        tuning_status=tuning_status,
        completed_trials=completed_trials,
        total_trials=total_trials,
        current_trial=meta.get("tuning_current_trial"),
        current_trial_score=meta.get("tuning_current_trial_score"),
        current_trial_state=meta.get("tuning_current_trial_state"),
        best_trial=meta.get("tuning_best_trial"),
        best_score=meta.get("tuning_best_score"),
        best_params=meta.get("tuning_best_params"),
        elapsed_seconds=elapsed_seconds,
        estimated_remaining_seconds=meta.get("tuning_estimated_remaining_seconds"),
        progress_pct=progress_pct,
        trial_counts={
            "complete": int(trial_counts.get("complete", 0)),
            "pruned": int(trial_counts.get("pruned", 0)),
            "fail": int(trial_counts.get("fail", 0)),
        },
        tuning_metric=meta.get("tuning_metric"),
        tuning_improved=meta.get("tuning_improved"),
        tuning_error=meta.get("tuning_error"),
    )


# ---------------------------------------------------------------------------
# Synchronous Optuna study execution (runs in worker thread)
# ---------------------------------------------------------------------------


def _build_trial_progress_snapshot(
    study: optuna.Study,
    trial: optuna.trial.FrozenTrial,
    algorithm: str,
    effective_n_trials: int,
    tune_start: float,
) -> Dict[str, Any]:
    """Build an immutable, JSON-safe progress snapshot after a finished trial."""
    elapsed = max(0.0, time.time() - tune_start)
    finished_count = len(study.trials)

    complete_count = sum(
        1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
    )
    pruned_count = sum(
        1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED
    )
    fail_count = sum(
        1 for t in study.trials if t.state == optuna.trial.TrialState.FAIL
    )

    best_trial_num: Optional[int] = None
    best_score_val: Optional[float] = None
    best_params_val: Optional[Dict[str, Any]] = None
    if complete_count > 0:
        best_t = study.best_trial
        best_trial_num = best_t.number + 1
        best_score_val = _sanitize_float(best_t.value, 6)
        best_params_val = _sanitize_for_json(_clean_best_params(best_t.params, algorithm))

    estimated_remaining: Optional[float]
    if finished_count >= effective_n_trials:
        estimated_remaining = 0.0
    elif finished_count > 0:
        avg_per_trial = elapsed / finished_count
        estimated_remaining = round(avg_per_trial * (effective_n_trials - finished_count), 2)
    else:
        estimated_remaining = None

    progress_pct = (
        round(min(100.0, (finished_count / effective_n_trials) * 100.0), 1)
        if effective_n_trials > 0
        else 0.0
    )

    return {
        "tuning_status": "RUNNING",
        "tuning_completed_trials": finished_count,
        "tuning_total_trials": effective_n_trials,
        "tuning_current_trial": trial.number + 1,
        "tuning_current_trial_score": _sanitize_float(trial.value, 6),
        "tuning_current_trial_state": trial.state.name,
        "tuning_best_trial": best_trial_num,
        "tuning_best_score": best_score_val,
        "tuning_best_params": best_params_val,
        "tuning_elapsed_seconds": round(elapsed, 2),
        "tuning_estimated_remaining_seconds": estimated_remaining,
        "tuning_progress_pct": progress_pct,
        "tuning_trial_counts": {
            "complete": complete_count,
            "pruned": pruned_count,
            "fail": fail_count,
        },
    }


def _execute_optuna_study(
    algorithm: str,
    task_type: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_trials: int,
    baseline_metrics: Dict[str, Any],
    existing_cv_results: Dict[str, Any],
    dataset_uuid: str,
    model_uuid: str,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    user_id: Optional[int] = None,
    user_uuid: Optional[str] = None,
    target_column: str = "",
    baseline_model_path: Optional[str] = None,
    feature_cols: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Synchronous worker function that runs the CPU-bound Optuna search and model evaluation.
    Must NOT perform async DB operations or use AsyncSession.
    Executed in a worker thread via asyncio.to_thread().
    """
    from app.services.mlflow_service import OptunaMLflowTracker

    effective_n_trials = get_effective_n_trials(algorithm, n_trials)
    opt_metric_name = "F1 Score" if task_type == "Classification" else "RMSE"
    logger.info(
        "Optuna tuning started: model_uuid=%s dataset_uuid=%s algorithm=%s n_trials=%d",
        model_uuid,
        dataset_uuid,
        algorithm,
        effective_n_trials,
    )

    tracker = OptunaMLflowTracker(
        user_id=user_id,
        user_uuid=user_uuid,
        dataset_uuid=dataset_uuid,
        model_uuid=model_uuid,
        algorithm=algorithm,
        task_type=task_type,
        target_column=target_column,
        n_trials=effective_n_trials,
        opt_metric=opt_metric_name,
    )
    resolved_features = list(feature_cols or list(X_train.columns))
    tracker.start_parent_run(
        feature_count=len(resolved_features),
        train_rows=len(X_train),
        test_rows=len(X_test),
        cv_method=str(existing_cv_results.get("cv_method", "")),
    )

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
    )

    objective = _build_objective(
        algorithm=algorithm,
        task_type=task_type,
        X_train=X_train,
        y_train=y_train,
        model_uuid=model_uuid,
    )

    tune_start = time.time()
    last_best_trial_num: Optional[int] = None

    def _trial_callback(current_study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        nonlocal last_best_trial_num
        snapshot = _build_trial_progress_snapshot(
            study=current_study,
            trial=trial,
            algorithm=algorithm,
            effective_n_trials=effective_n_trials,
            tune_start=tune_start,
        )
        trial_num = snapshot["tuning_current_trial"]
        trial_state = snapshot["tuning_current_trial_state"]
        score_str = (
            f"{snapshot['tuning_current_trial_score']:.6f}"
            if snapshot["tuning_current_trial_score"] is not None
            else "N/A"
        )
        best_str = (
            f"{snapshot['tuning_best_score']:.6f}"
            if snapshot["tuning_best_score"] is not None
            else "N/A"
        )
        logger.info(
            "Optuna trial finished: model_uuid=%s trial=%d/%d state=%s score=%s "
            "best_score=%s elapsed=%.2fs",
            model_uuid,
            trial_num,
            effective_n_trials,
            trial_state,
            score_str,
            best_str,
            snapshot["tuning_elapsed_seconds"],
        )

        trial_duration: Optional[float] = None
        if trial.datetime_start is not None and trial.datetime_complete is not None:
            trial_duration = max(
                0.0, (trial.datetime_complete - trial.datetime_start).total_seconds()
            )
        tracker.log_trial(
            trial_number=trial_num,
            state=trial_state,
            score=snapshot["tuning_current_trial_score"],
            params=_clean_best_params(trial.params, algorithm),
            duration_seconds=trial_duration,
        )

        new_best_num = snapshot["tuning_best_trial"]
        if new_best_num is not None and new_best_num != last_best_trial_num:
            last_best_trial_num = new_best_num
            logger.info(
                "Optuna best trial updated: model_uuid=%s best_trial=%d "
                "best_score=%s best_params=%s",
                model_uuid,
                new_best_num,
                best_str,
                snapshot["tuning_best_params"],
            )

        if progress_callback is not None:
            try:
                progress_callback(snapshot)
            except Exception as cb_exc:
                logger.warning(
                    "Progress callback failed for model_uuid=%s: %s",
                    model_uuid,
                    cb_exc,
                )

    try:
        study.optimize(
            objective,
            n_trials=effective_n_trials,
            timeout=None,
            show_progress_bar=False,
            callbacks=[_trial_callback],
            catch=(Exception,),
        )
        tune_duration = max(0.0, time.time() - tune_start)

        complete_trials = [
            t
            for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
        ]
        pruned_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
        failed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.FAIL]

        logger.info(
            "Optuna study finished: model_uuid=%s duration=%.2fs total=%d "
            "complete=%d pruned=%d fail=%d",
            model_uuid,
            tune_duration,
            len(study.trials),
            len(complete_trials),
            len(pruned_trials),
            len(failed_trials),
        )

        if not complete_trials:
            raise ValueError("All Optuna trials failed or were pruned. No best trial available.")

        best_trial = study.best_trial
        best_params = _clean_best_params(best_trial.params, algorithm)
        best_cv_score = float(best_trial.value)

        # Collect all trials (COMPLETE, PRUNED, FAIL) for persistence & frontend inspection
        all_trials: List[Dict[str, Any]] = []
        for t in study.trials:
            all_trials.append(
                {
                    "trial_number": t.number + 1,
                    "score": _sanitize_float(t.value, 6),
                    "params": _sanitize_for_json(_clean_best_params(t.params, algorithm)),
                    "state": t.state.name,
                }
            )

        # Train final tuned model on full X_train using best parameters (never X_test)
        logger.info(
            "Final tuned model fitting started: model_uuid=%s algorithm=%s",
            model_uuid,
            algorithm,
        )
        final_estimator = _build_estimator_from_params(algorithm, best_params)
        final_pipeline = _build_model_pipeline(final_estimator, task_type)

        final_fit_start = time.time()
        final_pipeline.fit(X_train, y_train)
        final_fit_duration = max(0.0, time.time() - final_fit_start)
        logger.info(
            "Final tuned model fitting completed: model_uuid=%s duration=%.2fs",
            model_uuid,
            final_fit_duration,
        )

        # Evaluate on the SAME untouched holdout test split (X_test, y_test)
        train_preds = final_pipeline.predict(X_train)
        test_preds = final_pipeline.predict(X_test)

        tuned_metrics, tuned_eval_details = _calculate_comprehensive_evaluation(
            task_type=task_type,
            pipeline=final_pipeline,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            train_preds=train_preds,
            test_preds=test_preds,
            cv_results=existing_cv_results,
        )

        improved = _is_improved(task_type, baseline_metrics, tuned_metrics)

        if task_type == "Classification":
            opt_metric = "F1 Score"
            baseline_score = float(baseline_metrics.get("F1 Score", 0.0))
            tuned_score = float(tuned_metrics.get("F1 Score", 0.0))
        else:
            opt_metric = "RMSE"
            baseline_score = float(baseline_metrics.get("RMSE", float("inf")))
            tuned_score = float(tuned_metrics.get("RMSE", float("inf")))

        logger.info(
            "Final model evaluation completed: model_uuid=%s improved=%s metric=%s "
            "baseline=%.6f tuned=%.6f",
            model_uuid,
            improved,
            opt_metric,
            baseline_score,
            tuned_score,
        )

        # Persist artifact if and only if tuned model strictly improves baseline
        tuned_model_path_str: Optional[str] = None
        if improved:
            models_dir = _get_models_dir()
            timestamp = int(time.time())
            filename = f"{dataset_uuid}_{algorithm.replace(' ', '_')}_tuned_{timestamp}.joblib"
            tuned_model_path = models_dir / filename
            joblib.dump(final_pipeline, tuned_model_path)
            tuned_model_path_str = str(tuned_model_path)
            logger.info(
                "Tuned artifact saved (replacing baseline reference on commit): "
                "model_uuid=%s file=%s",
                model_uuid,
                filename,
            )
        else:
            logger.info(
                "Baseline artifact retained (no improvement): model_uuid=%s",
                model_uuid,
            )

        trial_counts = {
            "complete": len(complete_trials),
            "pruned": len(pruned_trials),
            "fail": len(failed_trials),
        }

        mlflow_result = tracker.finalize_success(
            best_trial_number=best_trial.number + 1,
            best_cv_score=best_cv_score,
            best_params=best_params,
            tune_duration=tune_duration,
            final_fit_duration=final_fit_duration,
            total_trials=len(study.trials),
            trial_counts=trial_counts,
            baseline_score=_sanitize_float(baseline_score, 6),
            tuned_score=_sanitize_float(tuned_score, 6),
            improved=improved,
            tuned_metrics=_sanitize_for_json(tuned_metrics),
            baseline_metrics=_sanitize_for_json(baseline_metrics),
            final_pipeline=final_pipeline,
            baseline_model_path=baseline_model_path,
            feature_cols=resolved_features,
        )

        return {
            "improved": improved,
            "tuned_metrics": _sanitize_for_json(tuned_metrics),
            "best_params": _sanitize_for_json(best_params),
            "best_trial_number": best_trial.number + 1,
            "best_cv_score": _sanitize_float(best_cv_score, 6),
            "opt_metric": opt_metric,
            "baseline_score": _sanitize_float(baseline_score, 6),
            "tuned_score": _sanitize_float(tuned_score, 6),
            "tune_duration": tune_duration,
            "final_fit_duration": final_fit_duration,
            "tuned_model_path": tuned_model_path_str,
            "all_trials": all_trials,
            "tuned_eval_details": _sanitize_for_json(tuned_eval_details),
            "total_trials": len(study.trials),
            "effective_n_trials": effective_n_trials,
            "trial_counts": trial_counts,
            "mlflow_result": _sanitize_for_json(mlflow_result),
        }
    except Exception as exc:
        tracker.finalize_failure(error_message=f"{type(exc).__name__}: {exc}")
        raise


# ---------------------------------------------------------------------------
# Async progress persistence & failure-state helpers
# ---------------------------------------------------------------------------


async def _persist_progress_snapshot(model_uuid: str, snapshot: Dict[str, Any]) -> None:
    """Persist a single progress snapshot using a short-lived AsyncSession."""
    from app.database import AsyncSessionLocal

    async with AsyncSessionLocal() as db:
        stmt = select(TrainedModel).where(TrainedModel.uuid == model_uuid)
        result = await db.execute(stmt)
        rec = result.scalar_one_or_none()
        if rec is None:
            return

        meta = dict(rec.metadata_info or {})
        if meta.get("tuning_status") not in ("QUEUED", "RUNNING"):
            return

        meta.update(_sanitize_for_json(snapshot))
        rec.metadata_info = meta
        await db.commit()


async def _consume_progress_updates(
    model_uuid: str,
    queue: asyncio.Queue[Optional[Dict[str, Any]]],
    latest_state: Dict[str, Any],
) -> None:
    """
    Single sequential consumer on the event loop that batches/coalesces rapid
    trial updates and persists progress safely without concurrent JSONB writes.
    """
    pending_snapshot: Optional[Dict[str, Any]] = None
    last_write_time = 0.0

    while True:
        item = await queue.get()
        if item is None:
            # Flush latest pending snapshot before exiting
            if pending_snapshot is not None:
                try:
                    await _persist_progress_snapshot(model_uuid, pending_snapshot)
                except Exception as exc:
                    logger.warning(
                        "Failed to flush final progress snapshot: model_uuid=%s error=%s",
                        model_uuid,
                        exc,
                    )
            break

        pending_snapshot = item
        latest_state["snapshot"] = item

        # Drain any queued snapshots so we always persist the freshest state
        done = False
        while True:
            try:
                next_item = queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if next_item is None:
                done = True
                break
            pending_snapshot = next_item
            latest_state["snapshot"] = next_item

        now = time.monotonic()
        should_write = done or (now - last_write_time >= _PROGRESS_WRITE_INTERVAL_SECONDS)
        if should_write and pending_snapshot is not None:
            try:
                await _persist_progress_snapshot(model_uuid, pending_snapshot)
                last_write_time = time.monotonic()
                pending_snapshot = None
            except Exception as exc:
                logger.warning(
                    "Database progress persistence failed: model_uuid=%s error=%s",
                    model_uuid,
                    exc,
                )

        if done:
            break


async def _mark_tuning_failed(
    model_uuid: str,
    error_message: str,
    elapsed_seconds: Optional[float] = None,
    last_snapshot: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Transition a model's tuning_status to FAILED in a fresh, isolated DB session.
    Preserves existing baseline model artifacts, metrics, and hyperparameters.
    """
    from app.database import AsyncSessionLocal

    safe_error = error_message[:300]
    try:
        async with AsyncSessionLocal() as db:
            stmt = select(TrainedModel).where(TrainedModel.uuid == model_uuid)
            result = await db.execute(stmt)
            rec = result.scalar_one_or_none()
            if rec is None:
                logger.error(
                    "Unable to mark tuning FAILED; model not found: model_uuid=%s",
                    model_uuid,
                )
                return

            meta = dict(rec.metadata_info or {})
            if last_snapshot:
                meta.update(_sanitize_for_json(last_snapshot))

            meta["tuning_status"] = "FAILED"
            meta["tuning_error"] = safe_error
            if elapsed_seconds is not None:
                rounded = round(max(0.0, elapsed_seconds), 2)
                meta["tuning_duration"] = rounded
                meta["tuning_elapsed_seconds"] = rounded
            meta["tuning_estimated_remaining_seconds"] = 0.0

            rec.metadata_info = meta
            await db.commit()
            logger.info(
                "Database persistence completed for failure state: model_uuid=%s status=FAILED",
                model_uuid,
            )
    except Exception:
        logger.exception(
            "Critical failure marking tuning FAILED in database: model_uuid=%s",
            model_uuid,
        )


def _cleanup_uncommitted_artifact(artifact_path: Optional[str], model_uuid: str) -> None:
    """Remove a newly created tuned artifact if final DB persistence failed."""
    if not artifact_path:
        return
    try:
        p = Path(artifact_path)
        if p.exists():
            p.unlink()
            logger.info(
                "Removed uncommitted tuned artifact after persistence failure: model_uuid=%s "
                "file=%s",
                model_uuid,
                p.name,
            )
    except Exception as exc:
        logger.warning(
            "Failed to clean up uncommitted artifact: model_uuid=%s error=%s",
            model_uuid,
            exc,
        )


# ---------------------------------------------------------------------------
# Public: run_tuning (background task entry point)
# ---------------------------------------------------------------------------


async def run_tuning(
    dataset_uuid: str,
    model_uuid: str,
    user_id: int,
    n_trials: int = DEFAULT_N_TRIALS,
) -> None:
    """
    Background task entry point for Optuna hyperparameter tuning.

    Architecture:
      1. Short-lived AsyncSession: read model & preprocessing metadata, mark RUNNING, close session.
      2. Load dataset & split outside DB session; offload CPU-bound Optuna search to worker
         thread via asyncio.to_thread() while an async queue consumer persists live progress.
      3. Open fresh short-lived AsyncSession: persist results, mark COMPLETED (or FAILED via
         fallback session if persistence fails), close session.
    """
    from app.database import AsyncSessionLocal
    from app.models.user import User

    job_start = time.time()

    # -----------------------------------------------------------------------
    # Step 1: Short-lived session to load metadata and mark RUNNING
    # -----------------------------------------------------------------------
    try:
        async with AsyncSessionLocal() as db:
            stmt = select(TrainedModel).where(TrainedModel.uuid == model_uuid)
            result = await db.execute(stmt)
            record: Optional[TrainedModel] = result.scalar_one_or_none()

            if record is None:
                logger.error("Tuning aborted: model not found model_uuid=%s", model_uuid)
                return

            user_uuid_res = await db.execute(select(User.uuid).where(User.id == user_id))
            user_uuid_val = user_uuid_res.scalar_one_or_none()
            user_uuid_str = str(user_uuid_val) if user_uuid_val else None

            algorithm = str(record.algorithm)
            task_type = str(record.task_type)
            target_column = str(record.target_column)
            dataset_id = int(record.dataset_id)
            baseline_metrics = dict(record.metrics or {})
            existing_meta = dict(record.metadata_info or {})
            baseline_model_path = str(record.model_path) if record.model_path else None
            feature_cols = list(existing_meta.get("feature_columns") or [])
            current_duration = float(record.training_duration or 0.0)
            effective_n_trials = get_effective_n_trials(algorithm, n_trials)

            prep_stmt = select(DatasetPreprocessing).where(
                DatasetPreprocessing.dataset_id == dataset_id
            )
            prep_res = await db.execute(prep_stmt)
            preprocessing = prep_res.scalar_one_or_none()

            if not preprocessing or not preprocessing.clean_dataset_path:
                raise ValueError("Preprocessing record not found for dataset.")

            clean_path = Path(str(preprocessing.clean_dataset_path))
            if not clean_path.exists():
                raise ValueError(f"Clean dataset file not found: {clean_path.name}")

            running_meta = build_initial_tuning_metadata(
                existing_meta=existing_meta,
                algorithm=algorithm,
                n_trials=effective_n_trials,
                status="RUNNING",
            )
            record.metadata_info = running_meta
            await db.commit()
            logger.info(
                "Database persistence completed: model_uuid=%s status=RUNNING n_trials=%d",
                model_uuid,
                effective_n_trials,
            )
    except Exception as exc:
        logger.exception("Tuning initialization failed: model_uuid=%s error=%s", model_uuid, exc)
        await _mark_tuning_failed(
            model_uuid=model_uuid,
            error_message=f"Initialization failed: {exc}",
            elapsed_seconds=time.time() - job_start,
        )
        return

    # -----------------------------------------------------------------------
    # Step 2: Load data, split, and run CPU-bound Optuna search with live progress
    # -----------------------------------------------------------------------
    existing_cv_results = {
        "cv_score": existing_meta.get("cv_score"),
        "cv_score_std": existing_meta.get("cv_score_std"),
        "cv_f1": existing_meta.get("cv_f1"),
        "cv_method": existing_meta.get("cv_method", ""),
        "n_splits": existing_meta.get("cv_n_splits", 0),
    }

    loop = asyncio.get_running_loop()
    progress_queue: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()
    latest_state: Dict[str, Any] = {"snapshot": None}

    def _threadsafe_progress_callback(snapshot: Dict[str, Any]) -> None:
        if not loop.is_closed():
            loop.call_soon_threadsafe(progress_queue.put_nowait, snapshot)

    consumer_task = asyncio.create_task(
        _consume_progress_updates(model_uuid, progress_queue, latest_state)
    )

    try:
        df = (
            pd.read_csv(clean_path)
            if clean_path.suffix.lower() == ".csv"
            else pd.read_excel(clean_path)
        )

        X_train, X_test, y_train, y_test = _reconstruct_split(
            df=df,
            target_column=target_column,
            task_type=task_type,
            metadata_info=existing_meta,
        )

        results = await asyncio.to_thread(
            _execute_optuna_study,
            algorithm=algorithm,
            task_type=task_type,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            n_trials=effective_n_trials,
            baseline_metrics=baseline_metrics,
            existing_cv_results=existing_cv_results,
            dataset_uuid=dataset_uuid,
            model_uuid=model_uuid,
            progress_callback=_threadsafe_progress_callback,
            user_id=user_id,
            user_uuid=user_uuid_str,
            target_column=target_column,
            baseline_model_path=baseline_model_path,
            feature_cols=feature_cols,
        )
    except Exception as exc:
        logger.exception("Tuning execution failed: model_uuid=%s error=%s", model_uuid, exc)
        progress_queue.put_nowait(None)
        await consumer_task
        await _mark_tuning_failed(
            model_uuid=model_uuid,
            error_message=f"Optimization failed: {exc}",
            elapsed_seconds=time.time() - job_start,
            last_snapshot=latest_state.get("snapshot"),
        )
        return
    else:
        progress_queue.put_nowait(None)
        await consumer_task

    # -----------------------------------------------------------------------
    # Step 3: Open fresh short-lived session to persist final tuning results
    # -----------------------------------------------------------------------
    logger.info("Persisting final tuning results: model_uuid=%s", model_uuid)
    try:
        async with AsyncSessionLocal() as db:
            stmt = select(TrainedModel).where(TrainedModel.uuid == model_uuid)
            result = await db.execute(stmt)
            rec = result.scalar_one_or_none()

            if rec is None:
                logger.error("Tuning persistence error: model not found model_uuid=%s", model_uuid)
                _cleanup_uncommitted_artifact(results.get("tuned_model_path"), model_uuid)
                return

            meta = dict(rec.metadata_info or {})

            if results["improved"]:
                rec.metrics = results["tuned_metrics"]
                rec.hyperparameters = results["best_params"]
                if results["tuned_model_path"]:
                    rec.model_path = results["tuned_model_path"]
                rec.training_duration = (
                    current_duration + results["tune_duration"] + results["final_fit_duration"]
                )

                tuned_eval = results["tuned_eval_details"]
                meta["confusion_matrix"] = tuned_eval.get("confusion_matrix")
                meta["overfitting_detected"] = tuned_eval.get("overfitting_detected", False)
                meta["generalization_status"] = tuned_eval.get(
                    "generalization_status", "Good Generalization"
                )

            total_executed = int(results["total_trials"])
            trial_counts = results["trial_counts"]
            rounded_duration = round(float(results["tune_duration"]), 2)

            tuning_metadata: Dict[str, Any] = {
                "tuning_status": "COMPLETED",
                "tuning_n_trials": total_executed,
                "tuning_completed_trials": total_executed,
                "tuning_total_trials": int(results["effective_n_trials"]),
                "tuning_current_trial": total_executed,
                "tuning_current_trial_score": (
                    results["all_trials"][-1]["score"] if results["all_trials"] else None
                ),
                "tuning_current_trial_state": (
                    results["all_trials"][-1]["state"] if results["all_trials"] else None
                ),
                "tuning_best_trial": results["best_trial_number"],
                "tuning_best_score": results["best_cv_score"],
                "tuning_best_params": results["best_params"],
                "tuning_metric": results["opt_metric"],
                "tuning_duration": rounded_duration,
                "tuning_elapsed_seconds": rounded_duration,
                "tuning_estimated_remaining_seconds": 0.0,
                "tuning_progress_pct": 100.0,
                "tuning_trial_counts": trial_counts,
                "tuning_improved": results["improved"],
                "tuning_baseline_score": results["baseline_score"],
                "tuning_tuned_score": results["tuned_score"],
                "tuning_all_trials": results["all_trials"],
                "tuning_error": None,
            }
            meta.update(_sanitize_for_json(tuning_metadata))
            if results.get("mlflow_result"):
                meta.update(_sanitize_for_json(results["mlflow_result"]))
            rec.metadata_info = meta
            try:
                await db.commit()
            except Exception:
                await db.rollback()
                raise

        logger.info(
            "Optuna tuning completed: model_uuid=%s status=COMPLETED duration=%.2fs "
            "complete=%d pruned=%d fail=%d improved=%s",
            model_uuid,
            rounded_duration,
            trial_counts.get("complete", 0),
            trial_counts.get("pruned", 0),
            trial_counts.get("fail", 0),
            results["improved"],
        )

    except Exception as exc:
        logger.exception(
            "Failed to persist final tuning metadata: model_uuid=%s error=%s",
            model_uuid,
            exc,
        )
        _cleanup_uncommitted_artifact(results.get("tuned_model_path"), model_uuid)
        await _mark_tuning_failed(
            model_uuid=model_uuid,
            error_message=f"Result persistence failed: {exc}",
            elapsed_seconds=float(results.get("tune_duration", time.time() - job_start)),
            last_snapshot={
                "tuning_completed_trials": results.get("total_trials", 0),
                "tuning_total_trials": results.get("effective_n_trials", effective_n_trials),
                "tuning_trial_counts": results.get("trial_counts"),
            },
        )
