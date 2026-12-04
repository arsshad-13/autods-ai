"""Authenticated FastAPI routes for MLflow Experiment Tracking."""

from typing import Optional

from fastapi import APIRouter, Depends, Query

from app.core.dependencies import get_current_active_user
from app.models.user import User
from app.schemas.mlflow import (
    ExperimentListResponse,
    ExperimentRunDetail,
    ExperimentRunListResponse,
    ExperimentSummary,
)
from app.services import mlflow_service

router = APIRouter(prefix="/experiments", tags=["experiments"])

_MAX_PAGE_SIZE = 100


@router.get(
    "",
    response_model=ExperimentListResponse,
    summary="List MLflow experiments scoped to the current user",
)
async def list_experiments(
    current_user: User = Depends(get_current_active_user),
) -> ExperimentListResponse:
    """List AutoDS experiments and user-scoped run statistics."""
    return await mlflow_service.list_experiments(user_id=int(current_user.id))


@router.get(
    "/runs/{run_id}",
    response_model=ExperimentRunDetail,
    summary="Get detailed MLflow run metadata, parameters, metrics, and trials",
)
async def get_run_detail(
    run_id: str,
    current_user: User = Depends(get_current_active_user),
) -> ExperimentRunDetail:
    """
    Return run parameters, metrics, tags, artifact info, and nested Optuna trial runs.
    Returns 404 if the run does not exist or belongs to another user.
    """
    return await mlflow_service.get_run_detail(run_id=run_id, user_id=int(current_user.id))


@router.get(
    "/{experiment_id}",
    response_model=ExperimentSummary,
    summary="Get details of a single MLflow experiment",
)
async def get_experiment(
    experiment_id: str,
    current_user: User = Depends(get_current_active_user),
) -> ExperimentSummary:
    """Return user-scoped summary metrics for a specific MLflow experiment."""
    return await mlflow_service.get_experiment(
        experiment_id=experiment_id,
        user_id=int(current_user.id),
    )


@router.get(
    "/{experiment_id}/runs",
    response_model=ExperimentRunListResponse,
    summary="List paginated experiment runs owned by the current user",
)
async def list_experiment_runs(
    experiment_id: str,
    page: int = Query(default=1, ge=1, description="Page number (1-indexed)"),
    page_size: int = Query(default=20, ge=1, le=_MAX_PAGE_SIZE, description="Runs per page"),
    include_trials: bool = Query(
        default=False,
        description="Whether to include nested Optuna trial child runs",
    ),
    dataset_uuid: Optional[str] = Query(default=None, description="Filter by dataset UUID"),
    algorithm: Optional[str] = Query(default=None, description="Filter by algorithm name"),
    current_user: User = Depends(get_current_active_user),
) -> ExperimentRunListResponse:
    """List paginated runs in an experiment owned by the current user."""
    return await mlflow_service.list_experiment_runs(
        experiment_id=experiment_id,
        user_id=int(current_user.id),
        page=page,
        page_size=page_size,
        include_trials=include_trials,
        dataset_uuid=dataset_uuid,
        algorithm=algorithm,
    )
