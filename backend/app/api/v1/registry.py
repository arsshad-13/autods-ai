"""Authenticated FastAPI routes for MLflow Model Registry & Alias Governance."""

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
from app.services import mlflow_service, promotion_history_service

router = APIRouter(prefix="/registry", tags=["registry"])


async def _attach_promotion_history(
    *,
    db: AsyncSession,
    user_id: int,
    detail: RegisteredModelDetail,
) -> RegisteredModelDetail:
    """Populate authoritative promotion_history from PostgreSQL for an owned model."""
    detail.promotion_history = await promotion_history_service.get_promotion_history(
        db=db,
        user_id=user_id,
        registered_model_name=detail.name,
    )
    return detail


async def _record_promotion_audit_or_500(
    *,
    db: AsyncSession,
    user_id: int,
    acted_by_user_uuid: str,
    action_resp: AliasActionResponse,
    model_uuid_str: Optional[str],
) -> None:
    """
    Persist a PostgreSQL promotion audit row after a successful MLflow alias change.

    MLflow and PostgreSQL do not share an atomic transaction; if PostgreSQL fails
    after MLflow succeeded, raise HTTP 500 with an explicit partial-success message.
    """
    try:
        await promotion_history_service.record_promotion_event(
            db=db,
            user_id=user_id,
            acted_by_user_uuid=acted_by_user_uuid,
            registered_model_name=action_resp.model_name,
            alias=action_resp.alias,
            version=action_resp.version,
            action=action_resp.action,
            previous_champion_version=action_resp.previous_champion_version,
            model_uuid_str=model_uuid_str,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                f"Alias '{action_resp.alias}' was {action_resp.action} for "
                f"'{action_resp.model_name}' v{action_resp.version} in MLflow, "
                "but persisting the promotion audit event in PostgreSQL failed. "
                "The MLflow alias update was not rolled back."
            ),
        ) from exc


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

    detail = await mlflow_service.get_registered_model_detail(
        model_name=str(mlflow_meta["mlflow_registered_model_name"]),
        user_id=int(current_user.id),
    )
    return await _attach_promotion_history(
        db=db, user_id=int(current_user.id), detail=detail
    )


@router.get(
    "/models/{model_name}",
    response_model=RegisteredModelDetail,
    summary="Get registered model details and version history",
)
async def get_registered_model(
    model_name: str,
    current_user: User = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db),
) -> RegisteredModelDetail:
    """Return details, versions, aliases, and promotion history for an owned model."""
    detail = await mlflow_service.get_registered_model_detail(
        model_name=model_name,
        user_id=int(current_user.id),
    )
    return await _attach_promotion_history(
        db=db, user_id=int(current_user.id), detail=detail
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
    await _record_promotion_audit_or_500(
        db=db,
        user_id=int(current_user.id),
        acted_by_user_uuid=str(current_user.uuid),
        action_resp=action_resp,
        model_uuid_str=model_uuid_str,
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
    await _record_promotion_audit_or_500(
        db=db,
        user_id=int(current_user.id),
        acted_by_user_uuid=str(current_user.uuid),
        action_resp=action_resp,
        model_uuid_str=model_uuid_str,
    )
    return action_resp
