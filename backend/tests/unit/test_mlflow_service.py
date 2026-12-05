"""Unit tests for the MLflow Experiment Tracking & Model Registry service."""

from pathlib import Path
from unittest.mock import MagicMock

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.config import get_settings
from app.services import mlflow_service


def _configure_temp_mlflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, enabled: bool = True
) -> str:
    db_path = (tmp_path / "mlflow_unit.db").resolve()
    artifact_dir = (tmp_path / "mlflow_artifacts").resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{db_path.as_posix()}"

    settings = get_settings()
    monkeypatch.setattr(settings, "MLFLOW_ENABLED", enabled)
    monkeypatch.setattr(settings, "MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(settings, "MLFLOW_ARTIFACT_ROOT", str(artifact_dir))
    monkeypatch.setattr(settings, "MLFLOW_EXPERIMENT_PREFIX", "autods_unit")
    return uri


def _build_fitted_pipeline() -> Pipeline:
    x = np.array([[0.1, 1.0], [0.2, 2.0], [0.8, 3.0], [0.9, 4.0], [0.15, 1.2], [0.85, 3.8]])
    y = np.array([0, 0, 1, 1, 0, 1])
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression())])
    pipe.fit(x, y)
    return pipe


def test_experiment_and_registry_naming_conventions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify predictable experiment and collision-safe registered model naming."""
    settings = get_settings()
    monkeypatch.setattr(settings, "MLFLOW_EXPERIMENT_PREFIX", "autods")

    assert mlflow_service.get_experiment_name("Classification") == "autods-classification"
    assert mlflow_service.get_experiment_name("Regression") == "autods-regression"
    assert mlflow_service.get_experiment_name("Forecasting") == "autods-time-series"
    assert mlflow_service.get_experiment_name("Time Series") == "autods-time-series"

    reg_name = mlflow_service.build_registered_model_name(
        "Classification", "Random Forest", "ABC-123"
    )
    assert reg_name == "autods_classification_random_forest_abc-123"


def test_metric_normalization_and_secret_sanitization() -> None:
    """Metrics map cleanly and credentialed URLs are redacted."""
    cls_norm = mlflow_service._normalize_metrics(
        "Classification",
        {
            "Accuracy": 0.91,
            "F1 Score": 0.9,
            "ROC-AUC": 0.95,
            "Custom Score": float("nan"),
        },
    )
    assert cls_norm == {"accuracy": 0.91, "f1_score": 0.9, "roc_auc": 0.95}

    reg_norm = mlflow_service._normalize_metrics(
        "Regression",
        {"RMSE": 1.25, "MAE": 0.85, "R2": 0.88},
    )
    assert reg_norm == {"rmse": 1.25, "mae": 0.85, "r2": 0.88}

    for task_label in ("classification", "CLASSIFICATION", " Classification "):
        normalized = mlflow_service._normalize_metrics(task_label, {"F1 Score": 0.91})
        assert normalized == {"f1_score": 0.91}

    cleaned = mlflow_service._sanitize_text("postgresql+psycopg2://postgres:mysecret@localhost:5433/db")
    assert "mysecret" not in cleaned
    assert "postgres:***@" in cleaned


def test_disabled_mlflow_failover_is_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When MLFLOW_ENABLED is False, tracking returns cleanly and reads degrade gracefully."""
    _configure_temp_mlflow(tmp_path, monkeypatch, enabled=False)
    pipe = _build_fitted_pipeline()

    res = mlflow_service.track_baseline_model_run_sync(
        user_id=1,
        user_uuid="u-1",
        dataset_uuid="d-1",
        model_uuid="m-1",
        algorithm="Logistic Regression",
        task_type="Classification",
        target_column="approved",
        pipeline=pipe,
        feature_cols=["f1", "f2"],
        hyperparameters={"C": 1.0},
        metrics={"Accuracy": 0.9},
        training_duration=0.25,
        metadata_info={},
    )
    assert res == {"mlflow_tracking_status": "disabled"}

    tracker = mlflow_service.OptunaMLflowTracker(
        user_id=1,
        user_uuid="u-1",
        dataset_uuid="d-1",
        model_uuid="m-1",
        algorithm="Random Forest",
        task_type="Classification",
        target_column="approved",
        n_trials=3,
        opt_metric="Accuracy",
    )
    tracker.start_parent_run(
        feature_count=2, train_rows=4, test_rows=2, cv_method="StratifiedKFold"
    )
    assert tracker.enabled is False
    tracker.log_trial(
        trial_number=0,
        state="COMPLETE",
        params={"max_depth": 3},
        score=0.9,
        duration_seconds=0.1,
    )
    final_meta = tracker.finalize_success(
        best_trial_number=0,
        best_cv_score=0.9,
        best_params={"max_depth": 3},
        tune_duration=0.2,
        final_fit_duration=0.1,
        total_trials=1,
        trial_counts={"complete": 1, "pruned": 0, "fail": 0},
        baseline_score=0.85,
        tuned_score=0.9,
        improved=True,
        tuned_metrics={"Accuracy": 0.9},
        final_pipeline=pipe,
        feature_cols=["f1", "f2"],
    )
    assert final_meta == {"mlflow_tracking_status": "disabled"}

    exps = mlflow_service._list_experiments_sync(user_id=1)
    assert exps.mlflow_enabled is False
    assert exps.mlflow_available is False
    assert exps.experiments == []


def test_unreachable_http_mlflow_server_fails_fast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unreachable HTTP MLflow server fails fast and never crashes training."""
    settings = get_settings()
    monkeypatch.setattr(settings, "MLFLOW_ENABLED", True)
    monkeypatch.setattr(settings, "MLFLOW_TRACKING_URI", "http://127.0.0.1:59997")
    monkeypatch.setattr(settings, "MLFLOW_REQUEST_TIMEOUT_SECONDS", 0.5)

    res = mlflow_service.track_baseline_model_run_sync(
        user_id=1,
        user_uuid="u-1",
        dataset_uuid="d-1",
        model_uuid="m-1",
        algorithm="Logistic Regression",
        task_type="Classification",
        target_column="approved",
        pipeline=_build_fitted_pipeline(),
        feature_cols=["f1", "f2"],
        hyperparameters={},
        metrics={"Accuracy": 0.9},
        training_duration=0.1,
        metadata_info={},
    )
    assert res["mlflow_tracking_status"] == "unavailable"
    assert res["mlflow_last_error"]


def test_client_exception_during_logging_is_isolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulated MLflow client failure does not raise out of baseline tracking."""
    settings = get_settings()
    monkeypatch.setattr(settings, "MLFLOW_ENABLED", True)

    fake_client = MagicMock()
    fake_run = MagicMock()
    fake_run.info.run_id = "run-err-1"
    fake_client.create_run.return_value = fake_run
    fake_client.get_experiment_by_name.return_value = MagicMock(
        experiment_id="exp-1", lifecycle_stage="active"
    )
    fake_client.log_batch.side_effect = RuntimeError("simulated network blip")

    monkeypatch.setattr(mlflow_service, "_create_client", lambda: fake_client)

    res = mlflow_service.track_baseline_model_run_sync(
        user_id=2,
        user_uuid="u-2",
        dataset_uuid="d-2",
        model_uuid="m-2",
        algorithm="Random Forest",
        task_type="Classification",
        target_column="approved",
        pipeline=_build_fitted_pipeline(),
        feature_cols=["f1", "f2"],
        hyperparameters={"n_estimators": 10},
        metrics={"Accuracy": 0.85},
        training_duration=0.2,
        metadata_info={},
    )
    assert res["mlflow_tracking_status"] == "failed"
    assert "RuntimeError" in (res["mlflow_last_error"] or "")
    fake_client.set_terminated.assert_called_with("run-err-1", status="FAILED")


def test_full_mlflow_tracking_and_registry_alias_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Exercise real experiment creation/reuse, baseline run + pipeline artifact logging,
    Optuna parent + COMPLETE/PRUNED/FAIL trial logging, retained baseline vs improved tuned
    versioning, alias assignment/removal, and alias validation against isolated SQLite MLflow store.
    """
    uri = _configure_temp_mlflow(tmp_path, monkeypatch, enabled=True)
    pipe = _build_fitted_pipeline()
    baseline_joblib = tmp_path / "baseline.joblib"
    joblib.dump(pipe, baseline_joblib)

    # 1. Track baseline run
    base_meta = mlflow_service.track_baseline_model_run_sync(
        user_id=10,
        user_uuid="user-uuid-10",
        dataset_uuid="ds-uuid-1",
        model_uuid="model-uuid-1",
        algorithm="Random Forest",
        task_type="Classification",
        target_column="approved",
        pipeline=pipe,
        feature_cols=["f1", "f2"],
        hyperparameters={"n_estimators": 25},
        metrics={"Accuracy": 0.85, "F1 Score": 0.84, "CV Score": 0.82},
        training_duration=0.4,
        metadata_info={"train_rows": 4, "test_rows": 2, "cv_method": "StratifiedKFold"},
        preprocessing_actions=[{"action": "impute_numeric"}],
        is_best=True,
    )
    assert base_meta["mlflow_tracking_status"] == "logged"
    reg_name = base_meta["mlflow_registered_model_name"]
    assert base_meta["mlflow_model_version"] == "1"

    # Reload sklearn artifact directly from MLflow to confirm cloudpickle deserialization works
    mlflow.set_tracking_uri(uri)
    loaded = mlflow.sklearn.load_model(f"runs:/{base_meta['mlflow_run_id']}/model")
    preds = loaded.predict(pd.DataFrame({"f1": [0.1, 0.9], "f2": [1.0, 4.0]}).values)
    assert len(preds) == 2

    # 2. Optuna tracker logs parent + COMPLETE/PRUNED/FAIL child runs and creates v2 when improved
    tracker = mlflow_service.OptunaMLflowTracker(
        user_id=10,
        user_uuid="user-uuid-10",
        dataset_uuid="ds-uuid-1",
        model_uuid="model-uuid-1",
        algorithm="Random Forest",
        task_type="Classification",
        target_column="approved",
        n_trials=3,
        opt_metric="Accuracy",
    )
    tracker.start_parent_run(
        feature_count=2, train_rows=4, test_rows=2, cv_method="StratifiedKFold"
    )
    assert tracker.enabled is True
    tracker.log_trial(
        trial_number=0,
        state="COMPLETE",
        params={"n_estimators": 50},
        score=0.90,
        duration_seconds=0.1,
    )
    tracker.log_trial(
        trial_number=1,
        state="PRUNED",
        params={"n_estimators": 10},
        score=None,
        duration_seconds=0.05,
    )
    tracker.log_trial(trial_number=2, state="FAIL", params={}, score=None, duration_seconds=0.02)

    tune_meta = tracker.finalize_success(
        best_trial_number=0,
        best_cv_score=0.90,
        best_params={"n_estimators": 50},
        tune_duration=0.3,
        final_fit_duration=0.1,
        total_trials=3,
        trial_counts={"complete": 1, "pruned": 1, "fail": 1},
        baseline_score=0.85,
        tuned_score=0.92,
        improved=True,
        tuned_metrics={"Accuracy": 0.92, "CV Score": 0.90},
        final_pipeline=pipe,
        baseline_model_path=str(baseline_joblib),
        feature_cols=["f1", "f2"],
    )
    assert tune_meta["mlflow_tuning_status"] == "logged"
    assert tune_meta["mlflow_model_version"] == "2"

    # Inspect parent run detail + child trials
    run_detail = mlflow_service._get_run_detail_sync(tune_meta["mlflow_tuning_run_id"], user_id=10)
    assert run_detail.run_kind == "optuna_tuning"
    assert len(run_detail.child_trials) == 3
    states = {t.trial_number: t.state for t in run_detail.child_trials}
    assert states == {0: "COMPLETE", 1: "PRUNED", 2: "FAIL"}
    assert "model" in run_detail.artifacts

    # 3. Registry version inspection & alias governance
    reg_detail = mlflow_service._get_registered_model_detail_sync(reg_name, user_id=10)
    assert len(reg_detail.versions) == 2
    assert reg_detail.aliases.get("candidate") == "2"

    # Invalid alias rejected
    with pytest.raises(HTTPException) as exc_info:
        mlflow_service._assign_alias_sync(
            model_name=reg_name,
            version="2",
            alias="production",
            user_id=10,
            user_uuid="user-uuid-10",
        )
    assert exc_info.value.status_code == 400

    # Assign champion alias explicitly (must NOT store promotion_history on MLflow tag)
    promote_resp, _ = mlflow_service._assign_alias_sync(
        model_name=reg_name,
        version="2",
        alias="champion",
        user_id=10,
        user_uuid="user-uuid-10",
    )
    assert promote_resp.aliases.get("champion") == "2"
    champion = mlflow_service.get_champion_model_version_sync(reg_name, user_id=10)
    assert champion is not None
    assert champion.version == "2"

    rm_after_assign = mlflow.tracking.MlflowClient(tracking_uri=uri).get_registered_model(reg_name)
    assert "autods.promotion_history" not in (rm_after_assign.tags or {})

    # Remove champion alias (must NOT store promotion_history on MLflow tag)
    remove_resp, _ = mlflow_service._delete_alias_sync(
        model_name=reg_name,
        version="2",
        alias="champion",
        user_id=10,
        user_uuid="user-uuid-10",
    )
    assert "champion" not in remove_resp.aliases
    assert mlflow_service.get_champion_model_version_sync(reg_name, user_id=10) is None

    rm_after_remove = mlflow.tracking.MlflowClient(tracking_uri=uri).get_registered_model(reg_name)
    assert "autods.promotion_history" not in (rm_after_remove.tags or {})


def test_optuna_finalize_failure_closes_parent_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When Optuna fails mid-study, finalize_failure cleanly closes the parent MLflow run."""
    uri = _configure_temp_mlflow(tmp_path, monkeypatch, enabled=True)
    tracker = mlflow_service.OptunaMLflowTracker(
        user_id=11,
        user_uuid="user-uuid-11",
        dataset_uuid="ds-uuid-2",
        model_uuid="model-uuid-2",
        algorithm="XGBoost",
        task_type="Regression",
        target_column="price",
        n_trials=2,
        opt_metric="RMSE",
    )
    tracker.start_parent_run(feature_count=4, train_rows=20, test_rows=5, cv_method="KFold")
    assert tracker.parent_run_id is not None

    tracker.finalize_failure(error_message="Simulated Optuna crash")
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    closed_run = client.get_run(tracker.parent_run_id)
    assert closed_run.info.status == "FAILED"
    assert closed_run.data.tags.get("autods.error") == "Simulated Optuna crash"

def test_registered_model_and_version_pagination_helpers() -> None:
    """Both registry listing helpers follow page tokens until the final page."""
    class Page(list):
        def __init__(self, values, token):
            super().__init__(values)
            self.token = token

    client = MagicMock()
    model_page_one = Page([MagicMock(name="model-1")], "models-page-2")
    model_page_two = Page([MagicMock(name="model-2")], None)
    client.search_registered_models.side_effect = [model_page_one, model_page_two]

    models = mlflow_service._fetch_all_registered_models(client, filter_string="x = 'y'")
    assert models == model_page_one + model_page_two
    assert client.search_registered_models.call_count == 2
    assert client.search_registered_models.call_args_list[1].kwargs["page_token"] == "models-page-2"

    version_page_one = Page([MagicMock(version="1")], "versions-page-2")
    version_page_two = Page([MagicMock(version="2")], None)
    client.search_model_versions.side_effect = [version_page_one, version_page_two]

    versions = mlflow_service._fetch_all_model_versions(client, "example_model")
    assert versions == version_page_one + version_page_two
    assert client.search_model_versions.call_count == 2
    assert client.search_model_versions.call_args_list[1].kwargs["page_token"] == "versions-page-2"


def test_run_summary_prefers_best_tuned_classification_metric() -> None:
    """Optuna parent run summaries expose tuned metrics as eligible best metrics."""
    run = MagicMock()
    run.info.run_id = "run-tuned"
    run.info.experiment_id = "exp-classification"
    run.info.run_name = "tuning-run"
    run.info.status = "FINISHED"
    run.info.start_time = 1_000
    run.info.end_time = 2_000
    run.info.artifact_uri = None
    run.data.tags = {"autods.run_kind": "optuna_tuning", "autods.task_type": "Classification"}
    run.data.metrics = {"f1_score": 0.71, "tuned_f1_score": 0.84, "best_cv_score": 0.80}

    summary = mlflow_service._run_to_summary(run)
    assert summary.primary_metric_name == "best_cv_score"
    assert summary.primary_metric_value == 0.80
    assert summary.metrics["tuned_f1_score"] == 0.84


def test_experiment_summary_includes_tuned_metric_candidates() -> None:
    """Experiment best metric considers tuned holdout metrics as well as baseline metrics."""
    baseline = MagicMock()
    baseline.data.tags = {
        "autods.run_kind": "baseline_training",
        "autods.algorithm": "Logistic Regression",
        "autods.dataset_uuid": "dataset-1",
    }
    baseline.data.metrics = {"f1_score": 0.72}
    baseline.info.start_time = 2_000
    baseline.info.status = "FINISHED"

    tuning = MagicMock()
    tuning.data.tags = {
        "autods.run_kind": "optuna_tuning",
        "autods.algorithm": "Logistic Regression",
        "autods.dataset_uuid": "dataset-1",
    }
    tuning.data.metrics = {"f1_score": 0.72, "tuned_f1_score": 0.86}
    tuning.info.start_time = 1_000
    tuning.info.status = "FINISHED"

    experiment = MagicMock()
    experiment.name = "autods_unit-classification"
    experiment.experiment_id = "exp-1"
    experiment.lifecycle_stage = "active"
    experiment.tags = {}

    client = MagicMock()
    client.search_experiments.return_value = [experiment]
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(mlflow_service, "_create_client", lambda: client)
        monkeypatch.setattr(
            mlflow_service,
            "_fetch_all_user_runs_for_experiment",
            lambda *_args, **_kwargs: [baseline, tuning],
        )
        settings = get_settings()
        monkeypatch.setattr(settings, "MLFLOW_ENABLED", True)
        monkeypatch.setattr(settings, "MLFLOW_TRACKING_URI", "sqlite:///unused.db")
        monkeypatch.setattr(settings, "MLFLOW_EXPERIMENT_PREFIX", "autods_unit")
        response = mlflow_service._list_experiments_sync(user_id=10)
    finally:
        monkeypatch.undo()

    assert response.mlflow_available is True
    assert len(response.experiments) == 1
    assert response.experiments[0].best_metric_name == "tuned_f1_score"
    assert response.experiments[0].best_metric_value == 0.86


def test_registered_model_ownership_cannot_be_overwritten(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An existing registered model cannot be claimed by another user."""
    uri = _configure_temp_mlflow(tmp_path, monkeypatch)
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    client.create_registered_model(
        name="protected_model",
        tags={
            "autods.user_id": "10",
            "autods.user_uuid": "user-uuid-10",
        },
    )

    with pytest.raises(HTTPException) as exc_info:
        mlflow_service._ensure_registered_model(
            client=client,
            registered_name="protected_model",
            tags={
                "autods.user_id": "20",
                "autods.user_uuid": "user-uuid-20",
            },
            description="Unauthorized registration",
        )

    assert exc_info.value.status_code == 404
    stored_model = client.get_registered_model("protected_model")
    assert stored_model.tags["autods.user_id"] == "10"
    assert stored_model.tags["autods.user_uuid"] == "user-uuid-10"


def test_registered_model_without_owner_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A registered model without ownership metadata cannot be claimed."""
    uri = _configure_temp_mlflow(tmp_path, monkeypatch)
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    client.create_registered_model(name="unowned_model")

    with pytest.raises(HTTPException) as exc_info:
        mlflow_service._ensure_registered_model(
            client=client,
            registered_name="unowned_model",
            tags={"autods.user_id": "10"},
            description="Ownership validation",
        )

    assert exc_info.value.status_code == 404
    stored_model = client.get_registered_model("unowned_model")
    assert "autods.user_id" not in stored_model.tags


@pytest.mark.parametrize(
    ("run_owner", "run_dataset", "run_model"),
    [
        ("20", "ds-uuid-1", "model-uuid-1"),
        ("10", "another-dataset", "model-uuid-1"),
        ("10", "ds-uuid-1", "another-model"),
        ("", "ds-uuid-1", "model-uuid-1"),
    ],
)
def test_existing_run_rejects_incorrect_ownership_or_lineage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run_owner: str,
    run_dataset: str,
    run_model: str,
) -> None:
    """Existing runs must match the user, dataset, and model before artifact access."""
    uri = _configure_temp_mlflow(tmp_path, monkeypatch)
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    experiment_id = client.create_experiment("ownership_validation")
    run = client.create_run(
        experiment_id=experiment_id,
        tags={
            "autods.user_id": run_owner,
            "autods.dataset_uuid": run_dataset,
            "autods.model_uuid": run_model,
        },
    )

    model_path = tmp_path / "model.joblib"
    joblib.dump(_build_fitted_pipeline(), model_path)

    with pytest.raises(HTTPException) as exc_info:
        mlflow_service._register_existing_model_sync(
            user_id=10,
            user_uuid="user-uuid-10",
            dataset_uuid="ds-uuid-1",
            model_uuid="model-uuid-1",
            algorithm="Logistic Regression",
            task_type="Classification",
            target_column="approved",
            model_path=str(model_path),
            feature_cols=["f1", "f2"],
            metrics={"Accuracy": 0.9},
            hyperparameters={"C": 1.0},
            existing_run_id=run.info.run_id,
        )

    assert exc_info.value.status_code == 404
    expected_name = mlflow_service.build_registered_model_name(
        "Classification", "Logistic Regression", "model-uuid-1"
    )
    with pytest.raises(mlflow.exceptions.MlflowException):
        client.get_registered_model(expected_name)


def test_existing_run_with_matching_owner_and_lineage_can_be_registered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A legitimately owned run with the expected artifact remains registrable."""
    uri = _configure_temp_mlflow(tmp_path, monkeypatch)
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    experiment_id = client.create_experiment(
        mlflow_service.get_experiment_name("Classification")
    )
    run = client.create_run(
        experiment_id=experiment_id,
        tags={
            "autods.user_id": "10",
            "autods.user_uuid": "user-uuid-10",
            "autods.dataset_uuid": "ds-uuid-1",
            "autods.model_uuid": "model-uuid-1",
        },
    )

    pipeline = _build_fitted_pipeline()
    mlflow_service._log_fitted_sklearn_pipeline(
        client=client,
        run_id=run.info.run_id,
        pipeline=pipeline,
        feature_cols=["f1", "f2"],
        task_type="Classification",
        algorithm="Logistic Regression",
        model_metadata={
            "model_uuid": "model-uuid-1",
            "dataset_uuid": "ds-uuid-1",
        },
    )

    model_path = tmp_path / "owned_model.joblib"
    joblib.dump(pipeline, model_path)

    result = mlflow_service._register_existing_model_sync(
        user_id=10,
        user_uuid="user-uuid-10",
        dataset_uuid="ds-uuid-1",
        model_uuid="model-uuid-1",
        algorithm="Logistic Regression",
        task_type="Classification",
        target_column="approved",
        model_path=str(model_path),
        feature_cols=["f1", "f2"],
        metrics={"Accuracy": 0.9},
        hyperparameters={"C": 1.0},
        existing_run_id=run.info.run_id,
    )

    assert result["mlflow_tracking_status"] == "logged"
    assert result["mlflow_model_version"] == "1"
    registered = client.get_registered_model(result["mlflow_registered_model_name"])
    assert registered.tags["autods.user_id"] == "10"