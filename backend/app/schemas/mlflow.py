"""Pydantic schemas for MLflow Experiment Tracking and Model Registry APIs."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ExperimentSummary(BaseModel):
    """High-level summary of an MLflow experiment filtered to the current user's runs."""

    experiment_id: str
    name: str
    lifecycle_stage: str
    run_count: int = 0
    latest_run_time: Optional[str] = None
    model_types: List[str] = Field(default_factory=list)
    dataset_uuids: List[str] = Field(default_factory=list)
    best_metric_name: Optional[str] = None
    best_metric_value: Optional[float] = None
    latest_status: Optional[str] = None
    tags: Dict[str, str] = Field(default_factory=dict)


class ExperimentListResponse(BaseModel):
    """Response payload for listing user-scoped MLflow experiments."""

    mlflow_enabled: bool
    mlflow_available: bool
    tracking_uri_configured: bool
    message: Optional[str] = None
    experiments: List[ExperimentSummary] = Field(default_factory=list)


class ExperimentRunSummary(BaseModel):
    """Summary row for a single MLflow run in an experiment."""

    run_id: str
    experiment_id: str
    run_name: Optional[str] = None
    run_kind: str = "baseline_training"
    status: str
    algorithm: Optional[str] = None
    task_type: Optional[str] = None
    target_column: Optional[str] = None
    dataset_uuid: Optional[str] = None
    model_uuid: Optional[str] = None
    parent_run_id: Optional[str] = None
    primary_metric_name: Optional[str] = None
    primary_metric_value: Optional[float] = None
    metrics: Dict[str, float] = Field(default_factory=dict)
    duration_seconds: Optional[float] = None
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    artifact_uri: Optional[str] = None


class ExperimentRunListResponse(BaseModel):
    """Paginated runs list for a specific MLflow experiment."""

    experiment_id: str
    experiment_name: str
    total: int
    page: int
    page_size: int
    runs: List[ExperimentRunSummary] = Field(default_factory=list)


class TrialRunSummary(BaseModel):
    """Optuna trial details logged as a child MLflow run."""

    run_id: str
    trial_number: Optional[int] = None
    state: str
    objective_score: Optional[float] = None
    duration_seconds: Optional[float] = None
    params: Dict[str, str] = Field(default_factory=dict)


class ExperimentRunDetail(ExperimentRunSummary):
    """Full detail view for a single MLflow run including params, tags, and Optuna trials."""

    params: Dict[str, str] = Field(default_factory=dict)
    tags: Dict[str, str] = Field(default_factory=dict)
    artifacts: List[str] = Field(default_factory=list)
    registered_model_name: Optional[str] = None
    registered_model_version: Optional[str] = None
    tuning_summary: Optional[Dict[str, Any]] = None
    child_trials: List[TrialRunSummary] = Field(default_factory=list)


class PromotionEvent(BaseModel):
    """Recorded model alias promotion or removal event."""

    alias: str
    version: str
    previous_champion_version: Optional[str] = None
    action: str = "assigned"
    acted_by_user_uuid: Optional[str] = None
    acted_at: str


class ModelVersionInfo(BaseModel):
    """Detailed information about a single MLflow Model Registry version."""

    name: str
    version: str
    status: str
    run_id: Optional[str] = None
    source: Optional[str] = None
    model_uri: str
    description: Optional[str] = None
    aliases: List[str] = Field(default_factory=list)
    tags: Dict[str, str] = Field(default_factory=dict)
    metrics: Dict[str, float] = Field(default_factory=dict)
    algorithm: Optional[str] = None
    task_type: Optional[str] = None
    dataset_uuid: Optional[str] = None
    model_uuid: Optional[str] = None
    creation_timestamp: Optional[str] = None
    last_updated_timestamp: Optional[str] = None


class RegisteredModelSummary(BaseModel):
    """Summary entry for a registered model owned by the authenticated user."""

    name: str
    description: Optional[str] = None
    algorithm: Optional[str] = None
    task_type: Optional[str] = None
    dataset_uuid: Optional[str] = None
    model_uuid: Optional[str] = None
    latest_version: Optional[str] = None
    champion_version: Optional[str] = None
    aliases: Dict[str, str] = Field(default_factory=dict)
    version_count: int = 0
    metrics: Dict[str, float] = Field(default_factory=dict)
    creation_timestamp: Optional[str] = None
    last_updated_timestamp: Optional[str] = None


class RegisteredModelListResponse(BaseModel):
    """Response payload for listing registered models in the MLflow Registry."""

    mlflow_enabled: bool
    mlflow_available: bool
    message: Optional[str] = None
    models: List[RegisteredModelSummary] = Field(default_factory=list)


class RegisteredModelDetail(BaseModel):
    """Full registered model details with version history and promotion log."""

    name: str
    description: Optional[str] = None
    algorithm: Optional[str] = None
    task_type: Optional[str] = None
    dataset_uuid: Optional[str] = None
    model_uuid: Optional[str] = None
    champion_version: Optional[str] = None
    aliases: Dict[str, str] = Field(default_factory=dict)
    tags: Dict[str, str] = Field(default_factory=dict)
    creation_timestamp: Optional[str] = None
    last_updated_timestamp: Optional[str] = None
    versions: List[ModelVersionInfo] = Field(default_factory=list)
    promotion_history: List[PromotionEvent] = Field(default_factory=list)


class ModelVersionListResponse(BaseModel):
    """Response payload for listing versions of a registered model."""

    model_name: str
    champion_version: Optional[str] = None
    versions: List[ModelVersionInfo] = Field(default_factory=list)


class RegisterModelRequest(BaseModel):
    """Request body for explicitly registering an owned COMPLETED trained model."""

    model_uuid: str = Field(..., min_length=1, description="UUID of the trained model to register")


class AliasActionResponse(BaseModel):
    """Response returned after assigning or deleting a registered model version alias."""

    model_name: str
    version: str
    alias: str
    action: str
    previous_champion_version: Optional[str] = None
    aliases: Dict[str, str] = Field(default_factory=dict)
    message: str
