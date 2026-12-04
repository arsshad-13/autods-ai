"""Integration tests for inference history pagination, detail retrieval, and ownership."""

import uuid
from typing import Any, Dict

from httpx import AsyncClient


async def test_inference_history_pagination_detail_and_isolation(
    async_client: AsyncClient,
    auth_headers: Dict[str, str],
    other_auth_headers: Dict[str, str],
    trained_regression_bundle: Dict[str, Any],
) -> None:
    """Verify history pagination, detail endpoint, invalid UUID 404, and cross-user isolation."""
    dataset = trained_regression_bundle["dataset"]
    model = trained_regression_bundle["models"][0]

    # Generate 3 inference records (2 single, 1 batch)
    for area in (1300, 1900):
        resp = await async_client.post(
            f"/api/v1/datasets/{dataset.uuid}/models/{model.uuid}/predict",
            json={
                "features": {
                    "area_sqft": area,
                    "bedrooms": 3,
                    "age_years": 8,
                    "distance_km": 5.5,
                }
            },
            headers=auth_headers,
        )
        assert resp.status_code == 200

    batch_resp = await async_client.post(
        f"/api/v1/datasets/{dataset.uuid}/models/{model.uuid}/predict/batch",
        json={
            "rows": [
                {"area_sqft": 1500, "bedrooms": 3, "age_years": 10, "distance_km": 6.0},
                {"area_sqft": 2200, "bedrooms": 4, "age_years": 3, "distance_km": 3.2},
            ]
        },
        headers=auth_headers,
    )
    assert batch_resp.status_code == 200

    # Page 1 with page_size=2
    page1_resp = await async_client.get(
        "/api/v1/inference/history?page=1&page_size=2",
        headers=auth_headers,
    )
    assert page1_resp.status_code == 200
    page1 = page1_resp.json()
    assert page1["total"] == 3
    assert page1["page"] == 1
    assert page1["page_size"] == 2
    assert len(page1["records"]) == 2
    assert page1["records"][0]["inference_type"] == "batch"
    assert page1["records"][0]["row_count"] == 2

    # Page 2 with page_size=2
    page2_resp = await async_client.get(
        "/api/v1/inference/history?page=2&page_size=2",
        headers=auth_headers,
    )
    assert page2_resp.status_code == 200
    page2 = page2_resp.json()
    assert len(page2["records"]) == 1

    # Detail retrieval
    record_uuid = page1["records"][0]["uuid"]
    detail_resp = await async_client.get(
        f"/api/v1/inference/history/{record_uuid}",
        headers=auth_headers,
    )
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["uuid"] == record_uuid
    assert isinstance(detail["input_data"], list)
    assert "predictions" in detail["prediction_data"]

    # Other user sees empty history and gets 404 on detail
    other_list = await async_client.get("/api/v1/inference/history", headers=other_auth_headers)
    assert other_list.status_code == 200
    assert other_list.json()["total"] == 0

    other_detail = await async_client.get(
        f"/api/v1/inference/history/{record_uuid}",
        headers=other_auth_headers,
    )
    assert other_detail.status_code == 404

    # Non-existent UUID returns 404
    missing_detail = await async_client.get(
        f"/api/v1/inference/history/{uuid.uuid4()}",
        headers=auth_headers,
    )
    assert missing_detail.status_code == 404
