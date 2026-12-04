"""Authenticated FastAPI routes for MLflow Model Registry & Alias Governance."""

from datetime import datetime, timezone
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_current_active_user
from app.database import get_db
from app.models.dataset import Dataset
from app.models.trained_model import TrainedModel
from app.models.user import User
from app.schemas.mlflow import (
    AliasActionResponse,
    ModelVersionListResponse,
    RegisteredModelDetail,
    RegisteredModelListResponse,
    RegisterModelRequest,
)
from app.services import mlflow_service

router = APIRouter(prefix="/registry", tags=["registry"])


async def _sync_db_model_alias_metadata(
    *,
    db: AsyncSession,
    model_uuid_str: Optional[str],
    user_id: int,
    action_resp: AliasActionResponse,
    acted_by_user_uuid: str,
) -> None:
    """Update optional promotion audit metadata in TrainedModel.metadata_info when present."""
    if not model_uuid_str:
        return
    try:
        parsed_uuid = UUID(model_uuid_str)
    except ValueError:
        return

    stmt = (
        select(TrainedModel)
        .join(Dataset, TrainedModel.dataset_id == Dataset.id)
        .where(TrainedModel.uuid == parsed_uuid, Dataset.user_id == user_id)
    )
    rec = (await db.execute(stmt)).scalar_one_or_none()
    if rec is None:
        return

    meta = dict(rec.metadata_info or {})
    meta["mlflow_aliases"] = action_resp.aliases
    history = list(meta.get("mlflow_promotion_history") or [])
    history.insert(
        0,
        {
            "alias": action_resp.alias,
            "version": action_resp.version,
            "action": action_resp.action,
            "previous_champion_version": action_resp.previous_champion_version,
            "acted_by_user_uuid": acted_by_user_uuid,
            "acted_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    meta["mlflow_promotion_history"] = history[:20]
    rec.metadata_info = meta
    await db.commit()


@router.get(
    "/models",
    response_model=RegisteredModelListResponse,
    summary="List MLflow registered models owned by the current user",
)
async def list_registered_models(
    current_user: User = Depends(get_current_active_user),
) -> RegisteredModelListResponse:
    """List registered models owned by the authenticated user."""
    return await mlflow_service.list_registered_models(user_id=int(current_user.id))


@router.post(
    "/models/register",
    response_model=RegisteredModelDetail,
    status_code=status.HTTP_201_CREATED,
    summary="Explicitly register an owned completed trained model in MLflow Registry",
)
async def register_trained_model(
    request: RegisterModelRequest,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> RegisteredModelDetail:
    """Register an existing COMPLETED trained model artifact as a candidate version."""
    try:
        parsed_uuid = UUID(request.model_uuid)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid model UUID format.",
        )

    stmt = (
        select(TrainedModel, Dataset)
        .join(Dataset, TrainedModel.dataset_id == Dataset.id)
        .where(TrainedModel.uuid == parsed_uuid, Dataset.user_id == current_user.id)
    )
    row = (await db.execute(stmt)).first()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Trained model not found."
        )

    rec, dataset = row
    if rec.status != "COMPLETED" or not rec.model_path:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only COMPLETED models with a saved artifact can be registered.",
        )

    existing_meta = dict(rec.metadata_info or {})
    mlflow_meta = await mlflow_service.register_existing_model(
        user_id=int(current_user.id),
        user_uuid=str(current_user.uuid),
        dataset_uuid=str(dataset.uuid),
        model_uuid=str(rec.uuid),
        algorithm=str(rec.algorithm),
        task_type=str(rec.task_type),
        target_column=str(rec.target_column),
        model_path=str(rec.model_path),
        feature_cols=list(existing_meta.get("feature_columns") or []),
        metrics=dict(rec.metrics or {}),
        hyperparameters=dict(rec.hyperparameters or {}),
        existing_run_id=existing_meta.get("mlflow_tuning_run_id")
        or existing_meta.get("mlflow_run_id"),
    )
    rec.metadata_info = {**existing_meta, **mlflow_meta}
    await db.commit()

    return await mlflow_service.get_registered_model_detail(
        model_name=str(mlflow_meta["mlflow_registered_model_name"]),
        user_id=int(current_user.id),
    )


@router.get(
    "/models/{model_name}",
    response_model=RegisteredModelDetail,
    summary="Get registered model details and version history",
)
async def get_registered_model(
    model_name: str,
    current_user: User = Depends(get_current_active_user),
) -> RegisteredModelDetail:
    """Return details, versions, aliases, and promotion history for an owned model."""
    return await mlflow_service.get_registered_model_detail(
        model_name=model_name,
        user_id=int(current_user.id),
    )


@router.get(
    "/models/{model_name}/versions",
    response_model=ModelVersionListResponse,
    summary="List versions of a registered model",
)
async def list_model_versions(
    model_name: str,
    current_user: User = Depends(get_current_active_user),
) -> ModelVersionListResponse:
    """List versions and alias assignments for an owned registered model."""
    return await mlflow_service.list_model_versions(
        model_name=model_name,
        user_id=int(current_user.id),
    )


@router.post(
    "/models/{model_name}/versions/{version}/aliases/{alias}",
    response_model=AliasActionResponse,
    summary="Assign an allowed alias ('candidate' or 'champion') to a model version",
)
async def assign_model_alias(
    model_name: str,
    version: str,
    alias: str,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> AliasActionResponse:
    """Explicitly assign an allowed lifecycle alias to a specific owned model version."""
    action_resp, model_uuid_str = await mlflow_service.assign_model_alias(
        model_name=model_name,
        version=version,
        alias=alias,
        user_id=int(current_user.id),
        user_uuid=str(current_user.uuid),
    )
    await _sync_db_model_alias_metadata(
        db=db,
        model_uuid_str=model_uuid_str,
        user_id=int(current_user.id),
        action_resp=action_resp,
        acted_by_user_uuid=str(current_user.uuid),
    )
    return action_resp


@router.delete(
    "/models/{model_name}/versions/{version}/aliases/{alias}",
    response_model=AliasActionResponse,
    summary="Remove an alias from a registered model version",
)
async def remove_model_alias(
    model_name: str,
    version: str,
    alias: str,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> AliasActionResponse:
    """Remove an assigned lifecycle alias from a specific owned model version."""
    action_resp, model_uuid_str = await mlflow_service.delete_model_alias(
        model_name=model_name,
        version=version,
        alias=alias,
        user_id=int(current_user.id),
        user_uuid=str(current_user.uuid),
    )
    await _sync_db_model_alias_metadata(
        db=db,
        model_uuid_str=model_uuid_str,
        user_id=int(current_user.id),
        action_resp=action_resp,
        acted_by_user_uuid=str(current_user.uuid),
    )
    return action_resp
