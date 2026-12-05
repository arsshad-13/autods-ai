"""Unit tests for promotion_history_service and registry partial-failure handling."""

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from app.api.v1 import registry as registry_router
from app.models.model_promotion_event import ModelPromotionEvent
from app.schemas.mlflow import AliasActionResponse, PromotionEvent
from app.services import promotion_history_service


def _make_mock_async_db() -> MagicMock:
    db = MagicMock()
    db.add = MagicMock()
    db.commit = AsyncMock()
    db.rollback = AsyncMock()
    db.refresh = AsyncMock()
    db.execute = AsyncMock()
    return db


async def test_record_promotion_event_persists_assigned_and_nullable_actor() -> None:
    """record_promotion_event validates fields, resolves optional link, and commits row."""
    db = _make_mock_async_db()
    model_uuid = uuid.uuid4()
    actor_uuid = uuid.uuid4()

    scalar_result = MagicMock()
    scalar_result.scalar_one_or_none.return_value = 42
    db.execute.return_value = scalar_result

    event = await promotion_history_service.record_promotion_event(
        db=db,
        user_id=7,
        acted_by_user_uuid=str(actor_uuid),
        registered_model_name="autods_classification_rf_123",
        alias="CHAMPION",
        version="2",
        action="assigned",
        previous_champion_version="1",
        model_uuid_str=str(model_uuid),
    )

    assert isinstance(event, ModelPromotionEvent)
    assert event.user_id == 7
    assert event.trained_model_id == 42
    assert event.model_uuid == model_uuid
    assert event.alias == "champion"
    assert event.action == "assigned"
    assert event.version == "2"
    assert event.previous_champion_version == "1"
    assert event.acted_by_user_uuid == actor_uuid
    assert event.acted_at.tzinfo == timezone.utc
    db.add.assert_called_once_with(event)
    db.commit.assert_awaited_once()
    db.refresh.assert_awaited_once_with(event)


async def test_record_promotion_event_preserves_unknown_null_actor_and_missing_model() -> None:
    """Unknown actor stays None (never fabricated) and invalid/absent model_uuid is safe."""
    db = _make_mock_async_db()

    event = await promotion_history_service.record_promotion_event(
        db=db,
        user_id=7,
        acted_by_user_uuid=None,
        registered_model_name="autods_regression_ridge_abc",
        alias="candidate",
        version="1",
        action="removed",
        previous_champion_version=None,
        model_uuid_str="not-a-uuid",
    )

    assert event.trained_model_id is None
    assert event.model_uuid is None
    assert event.acted_by_user_uuid is None
    assert event.action == "removed"
    schema = promotion_history_service._event_to_schema(event)
    assert isinstance(schema, PromotionEvent)
    assert schema.acted_by_user_uuid is None


async def test_record_promotion_event_rejects_invalid_alias_or_action() -> None:
    """Invalid alias or action fails before touching the database."""
    db = _make_mock_async_db()

    with pytest.raises(ValueError, match="Unsupported alias"):
        await promotion_history_service.record_promotion_event(
            db=db,
            user_id=1,
            acted_by_user_uuid=str(uuid.uuid4()),
            registered_model_name="model_a",
            alias="production",
            version="1",
            action="assigned",
        )

    with pytest.raises(ValueError, match="Unsupported action"):
        await promotion_history_service.record_promotion_event(
            db=db,
            user_id=1,
            acted_by_user_uuid=str(uuid.uuid4()),
            registered_model_name="model_a",
            alias="champion",
            version="1",
            action="deleted",
        )
    db.add.assert_not_called()


async def test_record_promotion_event_rolls_back_and_reraises_on_db_error() -> None:
    """Database commit failure rolls back session and re-raises cleanly."""
    db = _make_mock_async_db()
    db.commit.side_effect = RuntimeError("postgres connection lost")

    with pytest.raises(RuntimeError, match="postgres connection lost"):
        await promotion_history_service.record_promotion_event(
            db=db,
            user_id=5,
            acted_by_user_uuid=str(uuid.uuid4()),
            registered_model_name="model_x",
            alias="champion",
            version="3",
            action="assigned",
        )

    db.rollback.assert_awaited_once()


async def test_get_promotion_history_maps_rows_in_query_order() -> None:
    """get_promotion_history converts ORM rows to PromotionEvent preserving query order."""
    db = _make_mock_async_db()
    actor_uuid = uuid.uuid4()
    ts_newer = datetime(2026, 12, 5, 10, 0, 5, tzinfo=timezone.utc)
    ts_older = datetime(2026, 12, 5, 10, 0, 1, tzinfo=timezone.utc)

    row_new = ModelPromotionEvent(
        id=2,
        user_id=5,
        registered_model_name="model_x",
        alias="champion",
        version="2",
        action="assigned",
        previous_champion_version="1",
        acted_by_user_uuid=actor_uuid,
        acted_at=ts_newer,
    )
    row_old = ModelPromotionEvent(
        id=1,
        user_id=5,
        registered_model_name="model_x",
        alias="champion",
        version="1",
        action="assigned",
        previous_champion_version=None,
        acted_by_user_uuid=None,
        acted_at=ts_older,
    )

    scalars_mock = MagicMock()
    scalars_mock.all.return_value = [row_new, row_old]
    exec_result = MagicMock()
    exec_result.scalars.return_value = scalars_mock
    db.execute.return_value = exec_result

    history = await promotion_history_service.get_promotion_history(
        db=db,
        user_id=5,
        registered_model_name="model_x",
    )

    assert len(history) == 2
    assert history[0].version == "2"
    assert history[0].acted_by_user_uuid == str(actor_uuid)
    assert history[1].version == "1"
    assert history[1].acted_by_user_uuid is None


async def test_registry_helper_returns_explicit_http_500_on_audit_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    If PostgreSQL persistence fails after MLflow alias mutation, registry returns HTTP 500
    with an explicit partial-success message stating MLflow was not rolled back.
    """
    db = _make_mock_async_db()

    async def _failing_record(**_kwargs: object) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(promotion_history_service, "record_promotion_event", _failing_record)

    action_resp = AliasActionResponse(
        model_name="autods_cls_rf",
        version="2",
        alias="champion",
        action="assigned",
        previous_champion_version="1",
        aliases={"champion": "2"},
        message="Alias 'champion' assigned to autods_cls_rf v2.",
    )

    with pytest.raises(HTTPException) as exc_info:
        await registry_router._record_promotion_audit_or_500(
            db=db,
            user_id=9,
            acted_by_user_uuid=str(uuid.uuid4()),
            action_resp=action_resp,
            model_uuid_str=str(uuid.uuid4()),
        )

    assert exc_info.value.status_code == 500
    detail = str(exc_info.value.detail)
    assert "MLflow" in detail
    assert "PostgreSQL failed" in detail
    assert "not rolled back" in detail
