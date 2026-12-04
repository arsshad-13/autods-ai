"""Integration tests for dataset upload, listing, profiling, preprocessing, and ownership."""

import uuid
from pathlib import Path
from typing import Dict

from httpx import AsyncClient


async def test_dataset_upload_list_get_delete_and_ownership(
    async_client: AsyncClient,
    auth_headers: Dict[str, str],
    other_auth_headers: Dict[str, str],
    fixtures_dir: Path,
) -> None:
    """Verify full dataset CRUD lifecycle and cross-user isolation."""
    csv_bytes = (fixtures_dir / "classification.csv").read_bytes()

    # Upload
    upload_resp = await async_client.post(
        "/api/v1/datasets/",
        files={"file": ("classification.csv", csv_bytes, "text/csv")},
        headers=auth_headers,
    )
    assert upload_resp.status_code == 201
    ds = upload_resp.json()
    ds_uuid = ds["uuid"]
    assert ds["original_filename"] == "classification.csv"
    assert ds["status"] == "uploaded"

    # List
    list_resp = await async_client.get("/api/v1/datasets/", headers=auth_headers)
    assert list_resp.status_code == 200
    assert any(item["uuid"] == ds_uuid for item in list_resp.json()["items"])

    # Get by owner
    get_resp = await async_client.get(f"/api/v1/datasets/{ds_uuid}", headers=auth_headers)
    assert get_resp.status_code == 200
    assert get_resp.json()["uuid"] == ds_uuid

    # Cross-user access blocked (404)
    other_get = await async_client.get(f"/api/v1/datasets/{ds_uuid}", headers=other_auth_headers)
    assert other_get.status_code == 404

    other_delete = await async_client.delete(
        f"/api/v1/datasets/{ds_uuid}", headers=other_auth_headers
    )
    assert other_delete.status_code == 404

    # Invalid UUID returns 422
    bad_uuid = await async_client.get("/api/v1/datasets/not-a-uuid", headers=auth_headers)
    assert bad_uuid.status_code == 422

    # Non-existent UUID returns 404
    missing_resp = await async_client.get(
        f"/api/v1/datasets/{uuid.uuid4()}", headers=auth_headers
    )
    assert missing_resp.status_code == 404

    # Delete by owner
    del_resp = await async_client.delete(f"/api/v1/datasets/{ds_uuid}", headers=auth_headers)
    assert del_resp.status_code == 204

    after_del = await async_client.get(f"/api/v1/datasets/{ds_uuid}", headers=auth_headers)
    assert after_del.status_code == 404


async def test_dataset_profile_and_preprocessing_flow(
    async_client: AsyncClient,
    auth_headers: Dict[str, str],
    fixtures_dir: Path,
) -> None:
    """Verify profiling background task and preprocessing plan/apply endpoints."""
    csv_bytes = (fixtures_dir / "categorical.csv").read_bytes()
    upload_resp = await async_client.post(
        "/api/v1/datasets/",
        files={"file": ("categorical.csv", csv_bytes, "text/csv")},
        headers=auth_headers,
    )
    assert upload_resp.status_code == 201
    ds_uuid = upload_resp.json()["uuid"]

    # Trigger profiling (ASGITransport runs FastAPI BackgroundTasks before returning)
    prof_trigger = await async_client.post(
        f"/api/v1/datasets/{ds_uuid}/profile", headers=auth_headers
    )
    assert prof_trigger.status_code == 200

    # Profile should now be persisted
    prof_get = await async_client.get(f"/api/v1/datasets/{ds_uuid}/profile", headers=auth_headers)
    assert prof_get.status_code == 200
    profile_data = prof_get.json()
    assert profile_data["row_count"] == 30

    # Generate & apply preprocessing plan
    plan_resp = await async_client.post(
        f"/api/v1/datasets/{ds_uuid}/preprocess/plan", headers=auth_headers
    )
    assert plan_resp.status_code == 200
    recs = plan_resp.json()["recommendations"]
    action_ids = [r["id"] for r in recs]

    apply_resp = await async_client.post(
        f"/api/v1/datasets/{ds_uuid}/preprocess/apply",
        json={"selected_actions": action_ids},
        headers=auth_headers,
    )
    assert apply_resp.status_code == 200
    assert apply_resp.json()["status"] == "COMPLETED"
