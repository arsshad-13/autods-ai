"""Unit tests for inference_history_service audit logging and queries."""

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from app.models.dataset import Dataset
from app.models.inference_log import InferenceLog
from app.models.trained_model import TrainedModel
from app.services import inference_history_service


async def test_log_inference_is_non_fatal_on_db_error() -> None:
    """A DB error while persisting an audit record must rollback and return None."""
    mock_db = MagicMock()
    mock_db.add = MagicMock()
    mock_db.commit = AsyncMock(side_effect=RuntimeError("DB unavailable"))
    mock_db.rollback = AsyncMock()

    result = await inference_history_service.log_inference(
        db=mock_db,
        user_id=1,
        dataset_id=2,
        model_id=3,
        inference_type="single",
        input_data={"age": 30},
        prediction_data={"prediction": 1},
        row_count=1,
    )

    assert result is None
    mock_db.rollback.assert_awaited_once()


async def test_get_inference_detail_missing_returns_404() -> None:
    """Non-existent or cross-user inference detail requests must return 404."""
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = None

    mock_db = MagicMock()
    mock_db.execute = AsyncMock(return_value=mock_result)

    with pytest.raises(HTTPException) as exc:
        await inference_history_service.get_inference_detail(
            db=mock_db,
            inference_uuid=uuid.uuid4(),
            user_id=99,
        )
    assert exc.value.status_code == 404


def test_build_item_and_detail_mapping() -> None:
    """Verify ORM -> schema mapping for summary and detail records."""
    ds_uuid = uuid.uuid4()
    m_uuid = uuid.uuid4()
    log_uuid = uuid.uuid4()
    now = datetime.now(timezone.utc)

    log = InferenceLog(
        id=42,
        uuid=log_uuid,
        user_id=7,
        dataset_id=3,
        model_id=5,
        inference_type="single",
        input_data={"age": 35},
        prediction_data={"prediction": 1},
        row_count=1,
        created_at=now,
    )
    log.dataset = Dataset(uuid=ds_uuid)
    log.model = TrainedModel(uuid=m_uuid, name="Random Forest (Auto)")

    item = inference_history_service._build_item(log)
    assert item.id == 42
    assert item.dataset_uuid == ds_uuid
    assert item.model_uuid == m_uuid
    assert item.model_name == "Random Forest (Auto)"

    detail = inference_history_service._build_detail(log)
    assert detail.input_data == {"age": 35}
    assert detail.prediction_data == {"prediction": 1}
