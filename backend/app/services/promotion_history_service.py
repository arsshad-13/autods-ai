"""Asynchronous PostgreSQL audit service for MLflow model alias promotion events."""

import logging
from datetime import datetime, timezone
from typing import List, Optional, Tuple, Union
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.dataset import Dataset
from app.models.model_promotion_event import ModelPromotionEvent
from app.models.trained_model import TrainedModel
from app.schemas.mlflow import PromotionEvent

logger = logging.getLogger(__name__)

_ALLOWED_ALIASES = frozenset({"candidate", "champion"})
_ALLOWED_ACTIONS = frozenset({"assigned", "removed"})


def _event_to_schema(event: ModelPromotionEvent) -> PromotionEvent:
    """Convert a ModelPromotionEvent ORM row into a PromotionEvent API schema."""
    ts = event.acted_at
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return PromotionEvent(
        alias=str(event.alias),
        version=str(event.version),
        previous_champion_version=(
            str(event.previous_champion_version)
            if event.previous_champion_version is not None
            else None
        ),
        action=str(event.action),
        acted_by_user_uuid=(
            str(event.acted_by_user_uuid)
            if event.acted_by_user_uuid is not None
            else None
        ),
        acted_at=ts.isoformat(),
    )


async def _resolve_owned_trained_model_link(
    db: AsyncSession,
    *,
    user_id: int,
    model_uuid_str: Optional[str],
) -> Tuple[Optional[int], Optional[UUID]]:
    """
    Resolve an optional owned TrainedModel primary key and UUID.

    Returns ``(trained_model_id, parsed_model_uuid)``. If the underlying
    TrainedModel row was replaced during dataset retraining, ``trained_model_id``
    is ``None`` while ``parsed_model_uuid`` is still preserved on the audit row.
    """
    if not model_uuid_str:
        return None, None
    try:
        parsed_uuid = UUID(str(model_uuid_str).strip())
    except ValueError:
        return None, None

    stmt = (
        select(TrainedModel.id)
        .join(Dataset, TrainedModel.dataset_id == Dataset.id)
        .where(TrainedModel.uuid == parsed_uuid, Dataset.user_id == int(user_id))
    )
    row_id = (await db.execute(stmt)).scalar_one_or_none()
    return (int(row_id) if row_id is not None else None), parsed_uuid


def _parse_actor_uuid(acted_by_user_uuid: Optional[Union[UUID, str]]) -> Optional[UUID]:
    """Parse an acting user's UUID when provided; returns None when absent."""
    if acted_by_user_uuid is None:
        return None
    if isinstance(acted_by_user_uuid, UUID):
        return acted_by_user_uuid
    text = str(acted_by_user_uuid).strip()
    if not text:
        return None
    return UUID(text)


async def record_promotion_event(
    *,
    db: AsyncSession,
    user_id: int,
    acted_by_user_uuid: Optional[Union[UUID, str]],
    registered_model_name: str,
    alias: str,
    version: str,
    action: str,
    previous_champion_version: Optional[str] = None,
    model_uuid_str: Optional[str] = None,
    acted_at: Optional[datetime] = None,
) -> ModelPromotionEvent:
    """
    Append an immutable alias promotion/removal audit row to PostgreSQL.

    Uses pure INSERT semantics (no read-modify-write) so concurrent requests do
    not overwrite earlier events. Rolls back and re-raises on database failure.
    """
    normalized_alias = alias.strip().lower()
    normalized_action = action.strip().lower()
    if normalized_alias not in _ALLOWED_ALIASES:
        raise ValueError(f"Unsupported alias '{alias}'.")
    if normalized_action not in _ALLOWED_ACTIONS:
        raise ValueError(f"Unsupported action '{action}'.")
    if not str(registered_model_name).strip():
        raise ValueError("registered_model_name must not be empty.")
    if not str(version).strip():
        raise ValueError("version must not be empty.")

    event_time = acted_at or datetime.now(timezone.utc)
    if event_time.tzinfo is None:
        event_time = event_time.replace(tzinfo=timezone.utc)

    try:
        parsed_actor_uuid = _parse_actor_uuid(acted_by_user_uuid)
        trained_model_id, parsed_model_uuid = await _resolve_owned_trained_model_link(
            db,
            user_id=user_id,
            model_uuid_str=model_uuid_str,
        )

        event = ModelPromotionEvent(
            user_id=int(user_id),
            trained_model_id=trained_model_id,
            model_uuid=parsed_model_uuid,
            registered_model_name=str(registered_model_name).strip(),
            alias=normalized_alias,
            version=str(version).strip(),
            action=normalized_action,
            previous_champion_version=(
                str(previous_champion_version).strip()
                if previous_champion_version is not None
                else None
            ),
            acted_by_user_uuid=parsed_actor_uuid,
            acted_at=event_time,
        )
        db.add(event)
        await db.commit()
        await db.refresh(event)
        return event
    except Exception as exc:
        await db.rollback()
        logger.error(
            "Failed to persist promotion audit event in PostgreSQL: "
            "user_id=%s model=%s alias=%s version=%s action=%s error=%s",
            user_id,
            registered_model_name,
            normalized_alias,
            version,
            normalized_action,
            f"{type(exc).__name__}: {exc}",
        )
        raise


async def get_promotion_history(
    *,
    db: AsyncSession,
    user_id: int,
    registered_model_name: str,
    limit: int = 200,
) -> List[PromotionEvent]:
    """
    Fetch authoritative promotion history for an owned registered model in
    newest-first chronological order (``acted_at DESC, id DESC``).
    """
    stmt = (
        select(ModelPromotionEvent)
        .where(
            ModelPromotionEvent.user_id == int(user_id),
            ModelPromotionEvent.registered_model_name == str(registered_model_name),
        )
        .order_by(ModelPromotionEvent.acted_at.desc(), ModelPromotionEvent.id.desc())
        .limit(limit)
    )
    rows = (await db.execute(stmt)).scalars().all()
    return [_event_to_schema(row) for row in rows]
