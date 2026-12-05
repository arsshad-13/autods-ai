"""Integration tests for MLflow Experiment Tracking and Model Registry APIs."""

from pathlib import Path
from typing import Any, Callable, Coroutine, Dict

import pytest
from httpx import AsyncClient

from app.config import get_settings
from app.models.user import User


@pytest.fixture
def isolated_mlflow_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Dict[str, Any]:
    """Configure an isolated local SQLite + artifact directory MLflow tracking store."""
    db_path = (tmp_path / "mlflow_integration.db").resolve()
    artifact_dir = (tmp_path / "mlflow_artifacts").resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{db_path.as_posix()}"

    settings = get_settings()
    monkeypatch.setattr(settings, "MLFLOW_ENABLED", True)
    monkeypatch.setattr(settings, "MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(settings, "MLFLOW_ARTIFACT_ROOT", str(artifact_dir))
    monkeypatch.setattr(settings, "MLFLOW_EXPERIMENT_PREFIX", "autods_int")
    return {"uri": uri, "artifact_dir": artifact_dir}


async def test_end_to_end_mlflow_training_tuning_registry_and_aliases(
    async_client: AsyncClient,
    test_user: User,
    auth_headers: Dict[str, str],
    other_auth_headers: Dict[str, str],
    dataset_bundle_factory: Callable[..., Coroutine[Any, Any, Dict[str, Any]]],
    isolated_mlflow_store: Dict[str, Any],
) -> None:
    """
    Verify full MLflow lifecycle integrated with real baseline training, Optuna
    tuning, registry governance, user ownership isolation, and joblib inference.
    """
    bundle = await dataset_bundle_factory(
        owner=test_user,
        fixture_filename="classification.csv",
        task_type="Classification",
        target_column="approved",
        train=True,
    )
    dataset = bundle["dataset"]
    models = bundle["models"]
    assert len(models) >= 1

    rf_model = next(
        (m for m in models if m.algorithm == "Random Forest"),
        models[0],
    )
    base_meta = rf_model.metadata_info or {}
    assert base_meta.get("mlflow_tracking_status") == "logged"
    assert base_meta.get("mlflow_run_id")
    reg_name = base_meta.get("mlflow_registered_model_name")
    assert reg_name

    # 1. User lists experiments -> sees autods_int-classification; other user sees empty
    exp_resp = await async_client.get("/api/v1/experiments", headers=auth_headers)
    assert exp_resp.status_code == 200
    exp_data = exp_resp.json()
    assert exp_data["mlflow_enabled"] is True
    assert exp_data["mlflow_available"] is True
    assert len(exp_data["experiments"]) == 1
    cls_exp = exp_data["experiments"][0]
    assert cls_exp["name"] == "autods_int-classification"
    assert cls_exp["run_count"] == len(models)

    other_exp_resp = await async_client.get("/api/v1/experiments", headers=other_auth_headers)
    assert other_exp_resp.status_code == 200
    assert other_exp_resp.json()["experiments"] == []

    # 2. List runs in experiment and inspect baseline run details
    exp_id = cls_exp["experiment_id"]
    runs_resp = await async_client.get(
        f"/api/v1/experiments/{exp_id}/runs",
        headers=auth_headers,
    )
    assert runs_resp.status_code == 200
    runs_body = runs_resp.json()
    assert runs_body["total"] == len(models)

    run_id = base_meta["mlflow_run_id"]
    detail_resp = await async_client.get(
        f"/api/v1/experiments/runs/{run_id}",
        headers=auth_headers,
    )
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["run_kind"] == "baseline_training"
    assert detail["algorithm"] == rf_model.algorithm
    assert "model" in detail["artifacts"]
    assert detail["registered_model_name"] == reg_name

    # Ownership check on experiment and run endpoints
    assert (
        await async_client.get(f"/api/v1/experiments/{exp_id}", headers=other_auth_headers)
    ).status_code == 404
    assert (
        await async_client.get(f"/api/v1/experiments/runs/{run_id}", headers=other_auth_headers)
    ).status_code == 404

    # 3. Trigger Optuna tuning -> creates parent + child trial runs
    tune_resp = await async_client.post(
        f"/api/v1/datasets/{dataset.uuid}/models/{rf_model.uuid}/tune",
        json={"n_trials": 3},
        headers=auth_headers,
    )
    assert tune_resp.status_code == 202

    refreshed_model = (
        await async_client.get(
            f"/api/v1/datasets/{dataset.uuid}/models/{rf_model.uuid}",
            headers=auth_headers,
        )
    ).json()
    tuned_meta = refreshed_model["metadata_info"]
    assert tuned_meta["tuning_status"] == "COMPLETED"
    assert tuned_meta["mlflow_tuning_status"] == "logged"
    tuning_run_id = tuned_meta["mlflow_tuning_run_id"]

    tuning_detail_resp = await async_client.get(
        f"/api/v1/experiments/runs/{tuning_run_id}",
        headers=auth_headers,
    )
    assert tuning_detail_resp.status_code == 200
    tuning_detail = tuning_detail_resp.json()
    assert tuning_detail["run_kind"] == "optuna_tuning"
    assert len(tuning_detail["child_trials"]) == 3

    # include_trials=true lists child runs as well
    with_trials = (
        await async_client.get(
            f"/api/v1/experiments/{exp_id}/runs?include_trials=true",
            headers=auth_headers,
        )
    ).json()
    assert with_trials["total"] >= len(models) + 4

    # 4. Registry endpoints, alias validation, explicit champion promotion & removal
    reg_list = (
        await async_client.get("/api/v1/registry/models", headers=auth_headers)
    ).json()
    assert reg_list["mlflow_available"] is True
    assert any(m["name"] == reg_name for m in reg_list["models"])

    other_reg_list = (
        await async_client.get("/api/v1/registry/models", headers=other_auth_headers)
    ).json()
    assert other_reg_list["models"] == []
    assert (
        await async_client.get(f"/api/v1/registry/models/{reg_name}", headers=other_auth_headers)
    ).status_code == 404

    reg_detail = (
        await async_client.get(f"/api/v1/registry/models/{reg_name}", headers=auth_headers)
    ).json()
    assert len(reg_detail["versions"]) >= 1
    latest_version = reg_detail["versions"][0]["version"]

    # Invalid alias rejected
    bad_alias_resp = await async_client.post(
        f"/api/v1/registry/models/{reg_name}/versions/{latest_version}/aliases/staging",
        headers=auth_headers,
    )
    assert bad_alias_resp.status_code == 400

    # Promote to champion explicitly
    promote_resp = await async_client.post(
        f"/api/v1/registry/models/{reg_name}/versions/{latest_version}/aliases/champion",
        headers=auth_headers,
    )
    assert promote_resp.status_code == 200
    assert promote_resp.json()["aliases"].get("champion") == latest_version

    # Verify TrainedModel.metadata_info no longer receives RMW alias/promotion writes
    # and PostgreSQL /registry detail exposes authoritative promotion history.
    model_after_promote = (
        await async_client.get(
            f"/api/v1/datasets/{dataset.uuid}/models/{rf_model.uuid}",
            headers=auth_headers,
        )
    ).json()
    assert "mlflow_aliases" not in model_after_promote["metadata_info"]
    assert "mlflow_promotion_history" not in model_after_promote["metadata_info"]

    detail_after_promote = (
        await async_client.get(f"/api/v1/registry/models/{reg_name}", headers=auth_headers)
    ).json()
    assert detail_after_promote["champion_version"] == latest_version
    assert detail_after_promote["aliases"].get("champion") == latest_version
    assert len(detail_after_promote["promotion_history"]) == 1
    assert detail_after_promote["promotion_history"][0]["action"] == "assigned"
    assert detail_after_promote["promotion_history"][0]["alias"] == "champion"
    assert detail_after_promote["promotion_history"][0]["version"] == latest_version

    # Explicit register endpoint registers an additional version and preserves PG history
    explicit_reg_resp = await async_client.post(
        "/api/v1/registry/models/register",
        json={"model_uuid": str(rf_model.uuid)},
        headers=auth_headers,
    )
    assert explicit_reg_resp.status_code == 201
    assert len(explicit_reg_resp.json()["versions"]) >= len(reg_detail["versions"]) + 1
    assert len(explicit_reg_resp.json()["promotion_history"]) == 1

    # Remove champion alias
    del_resp = await async_client.delete(
        f"/api/v1/registry/models/{reg_name}/versions/{latest_version}/aliases/champion",
        headers=auth_headers,
    )
    assert del_resp.status_code == 200
    assert "champion" not in del_resp.json()["aliases"]

    detail_after_delete = (
        await async_client.get(f"/api/v1/registry/models/{reg_name}", headers=auth_headers)
    ).json()
    assert len(detail_after_delete["promotion_history"]) == 2
    assert detail_after_delete["promotion_history"][0]["action"] == "removed"
    assert detail_after_delete["promotion_history"][1]["action"] == "assigned"

    # 5. Existing joblib prediction pipeline remains intact
    pred_resp = await async_client.post(
        f"/api/v1/datasets/{dataset.uuid}/models/{rf_model.uuid}/predict",
        json={"features": {"age": 38, "income": 68000, "credit_score": 710}},
        headers=auth_headers,
    )
    assert pred_resp.status_code == 200
    assert "prediction" in pred_resp.json()


async def test_mlflow_unreachable_never_blocks_training_tuning_or_inference(
    async_client: AsyncClient,
    test_user: User,
    auth_headers: Dict[str, str],
    dataset_bundle_factory: Callable[..., Coroutine[Any, Any, Dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    When MLflow server is unreachable, training, Optuna tuning, and joblib inference
    all succeed while experiment/registry read APIs degrade cleanly without crashing.
    """
    settings = get_settings()
    monkeypatch.setattr(settings, "MLFLOW_ENABLED", True)
    monkeypatch.setattr(settings, "MLFLOW_TRACKING_URI", "http://127.0.0.1:59998")
    monkeypatch.setattr(settings, "MLFLOW_REQUEST_TIMEOUT_SECONDS", 0.5)

    bundle = await dataset_bundle_factory(
        owner=test_user,
        fixture_filename="classification.csv",
        task_type="Classification",
        target_column="approved",
        train=True,
    )
    dataset = bundle["dataset"]
    model = bundle["models"][0]
    assert model.status == "COMPLETED"
    assert (model.metadata_info or {}).get("mlflow_tracking_status") == "unavailable"

    tune_resp = await async_client.post(
        f"/api/v1/datasets/{dataset.uuid}/models/{model.uuid}/tune",
        json={"n_trials": 2},
        headers=auth_headers,
    )
    assert tune_resp.status_code == 202

    model_resp = await async_client.get(
        f"/api/v1/datasets/{dataset.uuid}/models/{model.uuid}",
        headers=auth_headers,
    )
    assert model_resp.status_code == 200
    assert model_resp.json()["metadata_info"]["tuning_status"] == "COMPLETED"

    pred_resp = await async_client.post(
        f"/api/v1/datasets/{dataset.uuid}/models/{model.uuid}/predict",
        json={"features": {"age": 38, "income": 68000, "credit_score": 710}},
        headers=auth_headers,
    )
    assert pred_resp.status_code == 200

    exp_resp = await async_client.get("/api/v1/experiments", headers=auth_headers)
    assert exp_resp.status_code == 200
    assert exp_resp.json()["mlflow_available"] is False

    reg_resp = await async_client.get("/api/v1/registry/models", headers=auth_headers)
    assert reg_resp.status_code == 200
    assert reg_resp.json()["mlflow_available"] is False

    mut_resp = await async_client.post(
        "/api/v1/registry/models/some_model/versions/1/aliases/champion",
        headers=auth_headers,
    )
    assert mut_resp.status_code == 503
