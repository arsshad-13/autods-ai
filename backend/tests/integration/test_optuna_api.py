"""Integration tests for Optuna hyperparameter tuning API and PostgreSQL persistence."""

from typing import Any, Callable, Coroutine, Dict

from httpx import AsyncClient
from sqlalchemy import select

from app.models.dataset_preprocessing import DatasetPreprocessing
from app.models.trained_model import TrainedModel
from app.models.user import User


async def test_optuna_classification_tuning_api_and_progress_persistence(
    async_client: AsyncClient,
    auth_headers: Dict[str, str],
    other_auth_headers: Dict[str, str],
    trained_classification_bundle: Dict[str, Any],
) -> None:
    """
    End-to-end classification tuning via POST /tune, GET /models/{uuid},
    and GET /tune/progress, including 409 conflict and ownership checks.
    """
    dataset = trained_classification_bundle["dataset"]
    models = trained_classification_bundle["models"]
    rf_model = next(m for m in models if m.algorithm == "Random Forest")

    # Cross-user cannot tune another user's model
    foreign_resp = await async_client.post(
        f"/api/v1/datasets/{dataset.uuid}/models/{rf_model.uuid}/tune",
        json={"n_trials": 3},
        headers=other_auth_headers,
    )
    assert foreign_resp.status_code == 404

    # Trigger tuning (ASGITransport executes BackgroundTasks to completion before returning)
    tune_resp = await async_client.post(
        f"/api/v1/datasets/{dataset.uuid}/models/{rf_model.uuid}/tune",
        json={"n_trials": 3},
        headers=auth_headers,
    )
    assert tune_resp.status_code == 202
    body = tune_resp.json()
    assert body["tuning_status"] == "QUEUED"
    assert body["n_trials"] == 3

    # Verify model metadata persisted in DB
    model_resp = await async_client.get(
        f"/api/v1/datasets/{dataset.uuid}/models/{rf_model.uuid}",
        headers=auth_headers,
    )
    assert model_resp.status_code == 200
    meta = model_resp.json()["metadata_info"]
    assert meta["tuning_status"] == "COMPLETED"
    assert meta["tuning_completed_trials"] == 3
    assert meta["tuning_total_trials"] == 3
    assert meta["tuning_progress_pct"] == 100.0
    assert len(meta["tuning_all_trials"]) == 3

    # Verify /tune/progress matches GET /models/{uuid} consistently
    prog_resp = await async_client.get(
        f"/api/v1/datasets/{dataset.uuid}/models/{rf_model.uuid}/tune/progress",
        headers=auth_headers,
    )
    assert prog_resp.status_code == 200
    prog = prog_resp.json()
    assert prog["tuning_status"] == "COMPLETED"
    assert prog["completed_trials"] == 3
    assert prog["total_trials"] == 3
    assert prog["progress_pct"] == 100.0
    assert prog["best_trial"] == meta["tuning_best_trial"]
    assert prog["best_score"] == meta["tuning_best_score"]
    assert prog["trial_counts"]["complete"] >= 1


async def test_optuna_regression_tuning_all_supported_algorithms(
    async_client: AsyncClient,
    auth_headers: Dict[str, str],
    trained_regression_bundle: Dict[str, Any],
) -> None:
    """
    Verify regression tuning via API for Random Forest Regressor, Decision Tree Regressor,
    and Linear Regression (1 trial).
    """
    dataset = trained_regression_bundle["dataset"]
    models = trained_regression_bundle["models"]

    for algo, expected_trials in [
        ("Random Forest Regressor", 3),
        ("Decision Tree Regressor", 3),
        ("Linear Regression", 1),
    ]:
        model = next(m for m in models if m.algorithm == algo)
        resp = await async_client.post(
            f"/api/v1/datasets/{dataset.uuid}/models/{model.uuid}/tune",
            json={"n_trials": 3},
            headers=auth_headers,
        )
        assert resp.status_code == 202
        assert resp.json()["n_trials"] == expected_trials

        prog_resp = await async_client.get(
            f"/api/v1/datasets/{dataset.uuid}/models/{model.uuid}/tune/progress",
            headers=auth_headers,
        )
        assert prog_resp.status_code == 200
        prog = prog_resp.json()
        assert prog["tuning_status"] == "COMPLETED"
        assert prog["completed_trials"] == expected_trials
        assert prog["total_trials"] == expected_trials
        assert prog["tuning_metric"] == "RMSE"


async def test_optuna_concurrent_tuning_conflict_and_failure_transition(
    async_client: AsyncClient,
    auth_headers: Dict[str, str],
    db_env: Dict[str, Any],
    trained_classification_bundle: Dict[str, Any],
) -> None:
    """
    Verify 409 Conflict when model is already RUNNING, and verify clean FAILED
    transition when clean dataset file is missing while keeping baseline artifact.
    """
    dataset = trained_classification_bundle["dataset"]
    models = trained_classification_bundle["models"]
    dt_model = next(m for m in models if m.algorithm == "Decision Tree")
    original_model_path = dt_model.model_path

    # Simulate an active RUNNING job in DB -> POST /tune must return 409 Conflict
    session_factory = db_env["session_factory"]
    async with session_factory() as db:
        res = await db.execute(select(TrainedModel).where(TrainedModel.id == dt_model.id))
        rec = res.scalar_one()
        meta = dict(rec.metadata_info or {})
        meta["tuning_status"] = "RUNNING"
        rec.metadata_info = meta
        await db.commit()

    conflict_resp = await async_client.post(
        f"/api/v1/datasets/{dataset.uuid}/models/{dt_model.uuid}/tune",
        json={"n_trials": 3},
        headers=auth_headers,
    )
    assert conflict_resp.status_code == 409

    # Reset to COMPLETED and break clean_dataset_path to trigger real failure transition
    async with session_factory() as db:
        res = await db.execute(select(TrainedModel).where(TrainedModel.id == dt_model.id))
        rec = res.scalar_one()
        meta = dict(rec.metadata_info or {})
        meta.pop("tuning_status", None)
        rec.metadata_info = meta

        prep_res = await db.execute(
            select(DatasetPreprocessing).where(DatasetPreprocessing.dataset_id == dataset.id)
        )
        prep = prep_res.scalar_one()
        prep.clean_dataset_path = str(db_env["upload_dir"] / "non_existent_clean.csv")
        await db.commit()

    fail_trigger = await async_client.post(
        f"/api/v1/datasets/{dataset.uuid}/models/{dt_model.uuid}/tune",
        json={"n_trials": 3},
        headers=auth_headers,
    )
    assert fail_trigger.status_code == 202

    prog_resp = await async_client.get(
        f"/api/v1/datasets/{dataset.uuid}/models/{dt_model.uuid}/tune/progress",
        headers=auth_headers,
    )
    assert prog_resp.status_code == 200
    prog = prog_resp.json()
    assert prog["tuning_status"] == "FAILED"
    assert prog["tuning_error"] is not None

    model_after = await async_client.get(
        f"/api/v1/datasets/{dataset.uuid}/models/{dt_model.uuid}",
        headers=auth_headers,
    )
    assert model_after.status_code == 200
    assert model_after.json()["model_path"] == original_model_path


async def test_optuna_rejects_time_series_models(
    async_client: AsyncClient,
    auth_headers: Dict[str, str],
    test_user: User,
    dataset_bundle_factory: Callable[..., Coroutine[Any, Any, Dict[str, Any]]],
) -> None:
    """Verify tuning endpoint rejects Time Series / Forecasting models with 400."""
    ts_bundle = await dataset_bundle_factory(
        owner=test_user,
        fixture_filename="time_series.csv",
        task_type="Forecasting",
        target_column="revenue",
        train=True,
        datetime_column="date",
    )
    dataset = ts_bundle["dataset"]
    ts_model = ts_bundle["models"][0]

    resp = await async_client.post(
        f"/api/v1/datasets/{dataset.uuid}/models/{ts_model.uuid}/tune",
        json={"n_trials": 3},
        headers=auth_headers,
    )
    assert resp.status_code == 400
    assert "Time Series" in resp.json()["detail"]
