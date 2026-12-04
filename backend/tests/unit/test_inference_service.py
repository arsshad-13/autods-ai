"""Unit tests for model_inference_service validation and error handling."""

import uuid
from pathlib import Path
from unittest.mock import AsyncMock

import joblib
import pandas as pd
import pytest
from fastapi import HTTPException
from sklearn.linear_model import LogisticRegression

from app.models.trained_model import TrainedModel
from app.schemas.model_inference import BatchPredictionRequest, PredictionRequest
from app.services import inference_history_service, model_inference_service
from app.services.model_training_service import _build_model_pipeline


def _build_fitted_model_record(tmp_path: Path, task_type: str = "Classification") -> TrainedModel:
    X = pd.DataFrame({"age": [25, 45, 30, 50], "income": [30000, 80000, 40000, 90000]})
    y = pd.Series([0, 1, 0, 1])
    pipe = _build_model_pipeline(LogisticRegression(random_state=42), task_type)
    pipe.fit(X, y)

    artifact = tmp_path / "cls_model.joblib"
    joblib.dump(pipe, artifact)

    return TrainedModel(
        id=1,
        uuid=uuid.uuid4(),
        dataset_id=10,
        name="Logistic Regression (Auto)",
        algorithm="Logistic Regression",
        task_type=task_type,
        target_column="approved",
        status="COMPLETED",
        model_path=str(artifact),
        metadata_info={
            "feature_columns": ["age", "income"],
            "target_label_mapping": {"0": "No", "1": "Yes"},
        },
    )


async def test_predict_single_with_extra_features_and_audit_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single prediction ignores extra features and logs successful inference."""
    model_rec = _build_fitted_model_record(tmp_path)
    monkeypatch.setattr(model_inference_service, "get_model", AsyncMock(return_value=model_rec))
    log_spy = AsyncMock(return_value=None)
    monkeypatch.setattr(inference_history_service, "log_inference", log_spy)

    req = PredictionRequest(features={"age": 48, "income": 85000, "unexpected_col": "ignore_me"})
    resp = await model_inference_service.predict(
        dataset_uuid=uuid.uuid4(),
        model_uuid=model_rec.uuid,
        user_id=1,
        request=req,
        db=AsyncMock(),
    )

    assert resp.predicted_label in ("Yes", "No")
    assert resp.probabilities is not None
    assert abs(sum(resp.probabilities.values()) - 1.0) < 1e-6
    log_spy.assert_awaited_once()


async def test_predict_missing_and_invalid_features_do_not_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing features or non-numeric types raise 400 and never call log_inference."""
    model_rec = _build_fitted_model_record(tmp_path)
    monkeypatch.setattr(model_inference_service, "get_model", AsyncMock(return_value=model_rec))
    log_spy = AsyncMock(return_value=None)
    monkeypatch.setattr(inference_history_service, "log_inference", log_spy)

    with pytest.raises(HTTPException) as exc_missing:
        await model_inference_service.predict(
            dataset_uuid=uuid.uuid4(),
            model_uuid=model_rec.uuid,
            user_id=1,
            request=PredictionRequest(features={"age": 40}),
            db=AsyncMock(),
        )
    assert exc_missing.value.status_code == 400

    with pytest.raises(HTTPException) as exc_type:
        await model_inference_service.predict(
            dataset_uuid=uuid.uuid4(),
            model_uuid=model_rec.uuid,
            user_id=1,
            request=PredictionRequest(features={"age": "not-a-number", "income": 50000}),
            db=AsyncMock(),
        )
    assert exc_type.value.status_code == 400
    log_spy.assert_not_awaited()


async def test_predict_batch_validation_and_inhomogeneous_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty batch and row with missing feature raise 400 without audit logging."""
    model_rec = _build_fitted_model_record(tmp_path)
    monkeypatch.setattr(model_inference_service, "get_model", AsyncMock(return_value=model_rec))
    log_spy = AsyncMock(return_value=None)
    monkeypatch.setattr(inference_history_service, "log_inference", log_spy)

    with pytest.raises(HTTPException) as exc_empty:
        await model_inference_service.predict_batch(
            dataset_uuid=uuid.uuid4(),
            model_uuid=model_rec.uuid,
            user_id=1,
            request=BatchPredictionRequest(rows=[]),
            db=AsyncMock(),
        )
    assert exc_empty.value.status_code == 400

    with pytest.raises(HTTPException) as exc_partial:
        await model_inference_service.predict_batch(
            dataset_uuid=uuid.uuid4(),
            model_uuid=model_rec.uuid,
            user_id=1,
            request=BatchPredictionRequest(
                rows=[{"age": 30, "income": 40000}, {"age": 45}]
            ),
            db=AsyncMock(),
        )
    assert exc_partial.value.status_code == 400
    log_spy.assert_not_awaited()


async def test_predict_rejects_untrained_or_time_series_or_missing_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Incomplete models, time-series models, and missing artifacts raise appropriate errors."""
    model_rec = _build_fitted_model_record(tmp_path)
    monkeypatch.setattr(model_inference_service, "get_model", AsyncMock(return_value=model_rec))

    model_rec.status = "RUNNING"
    with pytest.raises(HTTPException) as exc_status:
        await model_inference_service.predict(
            uuid.uuid4(),
            model_rec.uuid,
            1,
            PredictionRequest(features={"age": 30, "income": 1}),
            AsyncMock(),
        )
    assert exc_status.value.status_code == 400

    model_rec.status = "COMPLETED"
    model_rec.task_type = "Forecasting"
    with pytest.raises(HTTPException) as exc_ts:
        await model_inference_service.predict(
            uuid.uuid4(),
            model_rec.uuid,
            1,
            PredictionRequest(features={"age": 30, "income": 1}),
            AsyncMock(),
        )
    assert exc_ts.value.status_code == 400

    model_rec.task_type = "Classification"
    model_rec.model_path = str(tmp_path / "does_not_exist.joblib")
    with pytest.raises(HTTPException) as exc_missing_file:
        await model_inference_service.predict(
            uuid.uuid4(),
            model_rec.uuid,
            1,
            PredictionRequest(features={"age": 30, "income": 1}),
            AsyncMock(),
        )
    assert exc_missing_file.value.status_code == 404
