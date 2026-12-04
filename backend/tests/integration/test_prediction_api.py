"""Integration tests for single/batch prediction APIs and audit logging."""

import uuid
from typing import Any, Dict

from httpx import AsyncClient
from sqlalchemy import func, select

from app.models.inference_log import InferenceLog
from app.models.user import User


async def _count_user_logs(db_env: Dict[str, Any], user_id: int) -> int:
    session_factory = db_env["session_factory"]
    async with session_factory() as db:
        res = await db.execute(
            select(func.count()).select_from(InferenceLog).where(InferenceLog.user_id == user_id)
        )
        return int(res.scalar_one())


async def test_single_and_batch_prediction_success_and_audit_logging(
    async_client: AsyncClient,
    auth_headers: Dict[str, str],
    test_user: User,
    db_env: Dict[str, Any],
    trained_classification_bundle: Dict[str, Any],
) -> None:
    """Verify single, batch, and extra-feature prediction create audit logs."""
    dataset = trained_classification_bundle["dataset"]
    model = trained_classification_bundle["models"][0]

    logs_before = await _count_user_logs(db_env, int(test_user.id))

    # Single prediction with extra unexpected feature (safely ignored)
    single_resp = await async_client.post(
        f"/api/v1/datasets/{dataset.uuid}/models/{model.uuid}/predict",
        json={
            "features": {
                "age": 38,
                "income": 68000,
                "credit_score": 710,
                "extra_unused_field": "ignored",
            }
        },
        headers=auth_headers,
    )
    assert single_resp.status_code == 200
    single_data = single_resp.json()
    assert single_data["predicted_label"] in ("Yes", "No")
    assert single_data["probabilities"] is not None

    # Batch prediction
    batch_resp = await async_client.post(
        f"/api/v1/datasets/{dataset.uuid}/models/{model.uuid}/predict/batch",
        json={
            "rows": [
                {"age": 24, "income": 31000, "credit_score": 540},
                {"age": 46, "income": 84000, "credit_score": 755},
            ]
        },
        headers=auth_headers,
    )
    assert batch_resp.status_code == 200
    batch_data = batch_resp.json()
    assert batch_data["total_rows"] == 2
    assert len(batch_data["predictions"]) == 2

    logs_after = await _count_user_logs(db_env, int(test_user.id))
    assert logs_after == logs_before + 2


async def test_prediction_validation_failures_and_ownership_do_not_create_audit_logs(
    async_client: AsyncClient,
    auth_headers: Dict[str, str],
    other_auth_headers: Dict[str, str],
    test_user: User,
    db_env: Dict[str, Any],
    trained_classification_bundle: Dict[str, Any],
) -> None:
    """
    Verify missing features, invalid types, empty batches, invalid UUIDs,
    unauthorized access, and cross-user ownership checks do not create audit logs.
    """
    dataset = trained_classification_bundle["dataset"]
    model = trained_classification_bundle["models"][0]

    logs_before = await _count_user_logs(db_env, int(test_user.id))

    # 1. Missing features (single)
    resp_missing = await async_client.post(
        f"/api/v1/datasets/{dataset.uuid}/models/{model.uuid}/predict",
        json={"features": {"age": 35}},
        headers=auth_headers,
    )
    assert resp_missing.status_code == 400

    # 2. Invalid data type (single)
    resp_invalid_type = await async_client.post(
        f"/api/v1/datasets/{dataset.uuid}/models/{model.uuid}/predict",
        json={"features": {"age": "invalid", "income": 50000, "credit_score": 650}},
        headers=auth_headers,
    )
    assert resp_invalid_type.status_code == 400

    # 3. Empty batch
    resp_empty_batch = await async_client.post(
        f"/api/v1/datasets/{dataset.uuid}/models/{model.uuid}/predict/batch",
        json={"rows": []},
        headers=auth_headers,
    )
    assert resp_empty_batch.status_code == 400

    # 4. Inhomogeneous batch missing feature in second row
    resp_partial_batch = await async_client.post(
        f"/api/v1/datasets/{dataset.uuid}/models/{model.uuid}/predict/batch",
        json={
            "rows": [
                {"age": 35, "income": 65000, "credit_score": 700},
                {"age": 40},
            ]
        },
        headers=auth_headers,
    )
    assert resp_partial_batch.status_code == 400

    # 5. Invalid dataset UUID (non-existent and malformed)
    resp_bad_ds = await async_client.post(
        f"/api/v1/datasets/{uuid.uuid4()}/models/{model.uuid}/predict",
        json={"features": {"age": 35, "income": 65000, "credit_score": 700}},
        headers=auth_headers,
    )
    assert resp_bad_ds.status_code == 404

    resp_malformed_ds = await async_client.post(
        f"/api/v1/datasets/not-a-uuid/models/{model.uuid}/predict",
        json={"features": {"age": 35, "income": 65000, "credit_score": 700}},
        headers=auth_headers,
    )
    assert resp_malformed_ds.status_code == 422

    # 6. Invalid model UUID
    resp_bad_model = await async_client.post(
        f"/api/v1/datasets/{dataset.uuid}/models/{uuid.uuid4()}/predict",
        json={"features": {"age": 35, "income": 65000, "credit_score": 700}},
        headers=auth_headers,
    )
    assert resp_bad_model.status_code == 404

    # 7. Unauthorized access (no Authorization header)
    resp_unauth = await async_client.post(
        f"/api/v1/datasets/{dataset.uuid}/models/{model.uuid}/predict",
        json={"features": {"age": 35, "income": 65000, "credit_score": 700}},
    )
    assert resp_unauth.status_code in (401, 403)

    # 8. Cross-user ownership validation
    resp_foreign = await async_client.post(
        f"/api/v1/datasets/{dataset.uuid}/models/{model.uuid}/predict",
        json={"features": {"age": 35, "income": 65000, "credit_score": 700}},
        headers=other_auth_headers,
    )
    assert resp_foreign.status_code == 404

    logs_after = await _count_user_logs(db_env, int(test_user.id))
    assert logs_after == logs_before
