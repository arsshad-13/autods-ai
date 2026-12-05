"""
MLflow Experiment Tracking & Model Registry integration service.

Architecture guarantees:
  - MLflow Tracking Server runs independently of FastAPI.
  - All MLflow I/O is synchronous client calls offloaded via asyncio.to_thread()
    when invoked from async endpoints or async services.
  - Uses explicit MlflowClient instances rather than process-global fluent state
    so concurrent requests and background Optuna threads remain isolated.
  - Never blocks or fails core model training, Optuna tuning, or joblib inference
    if MLflow is disabled or temporarily unavailable.
  - Never logs raw datasets, prediction inputs, secrets, or database credentials.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import socket
import tempfile
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import joblib
import mlflow
import mlflow.sklearn
from fastapi import HTTPException, status
from mlflow.entities import Metric, Param, Run
from mlflow.entities.model_registry import ModelVersion, RegisteredModel
from mlflow.exceptions import MlflowException
from mlflow.models import ModelSignature
from mlflow.tracking import MlflowClient
from mlflow.types.schema import ColSpec, DataType, Schema
from sklearn.utils.validation import check_is_fitted

from app.config import get_settings
from app.schemas.mlflow import (
    AliasActionResponse,
    ExperimentListResponse,
    ExperimentRunDetail,
    ExperimentRunListResponse,
    ExperimentRunSummary,
    ExperimentSummary,
    ModelVersionInfo,
    ModelVersionListResponse,
    RegisteredModelDetail,
    RegisteredModelListResponse,
    RegisteredModelSummary,
    TrialRunSummary,
)

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

logger = logging.getLogger(__name__)

ALLOWED_ALIASES = frozenset({"candidate", "champion"})

_CLASSIFICATION_METRIC_MAP = {
    "Accuracy": "accuracy",
    "Precision": "precision",
    "Recall": "recall",
    "F1 Score": "f1_score",
    "ROC-AUC": "roc_auc",
    "CV Score": "cv_score",
    "CV Score Std": "cv_score_std",
    "Train Accuracy": "train_accuracy",
    "Test Accuracy": "test_accuracy",
}

_REGRESSION_METRIC_MAP = {
    "RMSE": "rmse",
    "MAE": "mae",
    "R2": "r2",
    "MAPE": "mape",
    "CV Score": "cv_score",
    "CV Score Std": "cv_score_std",
    "Train RMSE": "train_rmse",
    "Train R2": "train_r2",
}

_CREDENTIAL_PATTERN = re.compile(r"://([^:@/\s]+):([^@/\s]+)@")


class MLflowUnavailableError(RuntimeError):
    """Raised internally when MLflow is disabled or unreachable."""


def _sanitize_text(text: str, max_len: int = 300) -> str:
    """Strip credentials/secrets from error strings or URIs before storing/returning."""
    cleaned = _CREDENTIAL_PATTERN.sub(r"://\1:***@", str(text or ""))
    return cleaned[:max_len]


def _ms_to_iso(timestamp_ms: Optional[int]) -> Optional[str]:
    """Convert epoch milliseconds from MLflow entities into an ISO-8601 UTC string."""
    if timestamp_ms is None:
        return None
    try:
        return datetime.fromtimestamp(float(timestamp_ms) / 1000.0, tz=timezone.utc).isoformat()
    except (ValueError, TypeError, OSError):
        return None


def _safe_float(val: Any) -> Optional[float]:
    """Return finite float or None."""
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _truncate_param(val: Any, max_len: int = 450) -> str:
    """Serialize parameter values deterministically within MLflow parameter limits."""
    if isinstance(val, (dict, list, tuple)):
        text = json.dumps(val, default=str, sort_keys=True)
    else:
        text = str(val)
    return _sanitize_text(text, max_len=max_len)


@lru_cache(maxsize=1)
def _get_git_commit_sha() -> Optional[str]:
    """Best-effort read of local HEAD commit SHA without subprocess side effects."""
    try:
        repo_root = Path(__file__).resolve().parents[3]
        head_file = repo_root / ".git" / "HEAD"
        if not head_file.exists():
            return None
        content = head_file.read_text(encoding="utf-8").strip()
        if content.startswith("ref: "):
            ref_path = repo_root / ".git" / content.split(" ", 1)[1].strip()
            if ref_path.exists():
                return ref_path.read_text(encoding="utf-8").strip()[:12]
        return content[:12] if content else None
    except Exception:
        return None


def get_experiment_name(task_type: str) -> str:
    """Map an AutoDS task type to a predictable MLflow experiment name."""
    settings = get_settings()
    prefix = (settings.MLFLOW_EXPERIMENT_PREFIX or "autods").strip("-")
    normalized = task_type.strip().lower()
    if normalized == "classification":
        return f"{prefix}-classification"
    if normalized in ("forecasting", "time series"):
        return f"{prefix}-time-series"
    return f"{prefix}-regression"


def get_all_expected_experiment_names() -> List[str]:
    """Return the canonical AutoDS experiment names in display order."""
    return [
        get_experiment_name("Classification"),
        get_experiment_name("Regression"),
        get_experiment_name("Forecasting"),
    ]


def build_registered_model_name(task_type: str, algorithm: str, model_uuid: str) -> str:
    """
    Build a deterministic, collision-safe MLflow registered model name:
    autods_<task>_<algorithm>_<model_uuid>.
    """
    settings = get_settings()
    prefix = re.sub(
        r"[^a-z0-9_]+", "_", (settings.MLFLOW_EXPERIMENT_PREFIX or "autods").lower()
    ).strip("_")
    task_slug = re.sub(r"[^a-z0-9]+", "_", task_type.strip().lower()).strip("_")
    algo_slug = re.sub(r"[^a-z0-9]+", "_", algorithm.strip().lower()).strip("_")
    uuid_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(model_uuid).strip().lower())
    return f"{prefix}_{task_slug}_{algo_slug}_{uuid_slug}"


def _resolve_artifact_root_uri() -> str:
    """Resolve configured MLFLOW_ARTIFACT_ROOT into a file URI for local/test tracking stores."""
    settings = get_settings()
    raw_root = Path(settings.MLFLOW_ARTIFACT_ROOT or "storage/mlflow-artifacts")
    if not raw_root.is_absolute():
        backend_root = Path(__file__).resolve().parents[2]
        raw_root = backend_root / raw_root
    raw_root.mkdir(parents=True, exist_ok=True)
    return raw_root.resolve().as_uri()


def _is_http_uri(uri: str) -> bool:
    parsed = urlparse(uri)
    return parsed.scheme.lower() in ("http", "https")


def _ensure_tracking_reachable(tracking_uri: str, timeout_seconds: float) -> None:
    """
    Perform a fast TCP preflight check for HTTP tracking URIs so unreachable MLflow
    servers fail in milliseconds rather than blocking training behind HTTP retries.
    """
    if not _is_http_uri(tracking_uri):
        return
    parsed = urlparse(tracking_uri)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=min(max(timeout_seconds, 0.5), 2.5)):
            return
    except OSError as exc:
        raise MLflowUnavailableError(
            f"MLflow tracking server unreachable at {parsed.scheme}://{host}:{port}"
        ) from exc


def _create_client() -> MlflowClient:
    """Create an explicit MlflowClient after validating enabled flag and reachability."""
    settings = get_settings()
    if not settings.MLFLOW_ENABLED:
        raise MLflowUnavailableError("MLflow integration is disabled via configuration.")
    uri = (settings.MLFLOW_TRACKING_URI or "").strip()
    if not uri:
        raise MLflowUnavailableError("MLFLOW_TRACKING_URI is not configured.")
    _ensure_tracking_reachable(uri, settings.MLFLOW_REQUEST_TIMEOUT_SECONDS)
    return MlflowClient(tracking_uri=uri)


def _get_or_create_experiment(client: MlflowClient, experiment_name: str) -> str:
    """Fetch an active experiment by name or create it safely without duplicates."""
    existing = client.get_experiment_by_name(experiment_name)
    if existing is not None:
        if getattr(existing, "lifecycle_stage", "active") == "deleted":
            client.restore_experiment(existing.experiment_id)
        return str(existing.experiment_id)

    settings = get_settings()
    try:
        # For HTTP tracking servers let server-side --default-artifact-root control storage
        if _is_http_uri(settings.MLFLOW_TRACKING_URI):
            return str(client.create_experiment(experiment_name))
        return str(
            client.create_experiment(
                experiment_name,
                artifact_location=_resolve_artifact_root_uri(),
            )
        )
    except MlflowException:
        # Handle race condition when two models create the same experiment concurrently
        retry_existing = client.get_experiment_by_name(experiment_name)
        if retry_existing is not None:
            return str(retry_existing.experiment_id)
        raise


def _is_classification_task(task_type: Optional[str]) -> bool:
    """Return whether a task label represents classification, regardless of casing."""
    return str(task_type or "").strip().casefold() in {"classification", "classifier"}


def _normalize_metrics(task_type: str, metrics: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """Normalize AutoDS metrics dictionaries into canonical numerical MLflow metric names."""
    if not metrics:
        return {}
    mapping = (
        _CLASSIFICATION_METRIC_MAP
        if _is_classification_task(task_type)
        else _REGRESSION_METRIC_MAP
    )
    normalized: Dict[str, float] = {}
    for raw_key, raw_val in metrics.items():
        fval = _safe_float(raw_val)
        if fval is None:
            continue
        target_key = mapping.get(
            raw_key,
            re.sub(r"[^a-zA-Z0-9_.\-/ ]+", "_", str(raw_key)).strip().lower().replace(" ", "_"),
        )
        normalized[target_key] = fval
    return normalized


def _build_schema_only_signature(feature_cols: List[str], task_type: str) -> ModelSignature:
    """Construct an MLflow ModelSignature from column names/types without inspecting raw rows."""
    input_schema = Schema([ColSpec(DataType.double, str(col)) for col in feature_cols])
    out_type = DataType.long if _is_classification_task(task_type) else DataType.double
    output_schema = Schema([ColSpec(out_type)])
    return ModelSignature(inputs=input_schema, outputs=output_schema)


def _log_fitted_sklearn_pipeline(
    *,
    client: MlflowClient,
    run_id: str,
    pipeline: Any,
    feature_cols: List[str],
    task_type: str,
    algorithm: str,
    model_metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Validate a fitted sklearn Pipeline and log it to the specified MLflow run
    without leaking raw data rows or using global thread-local active run state.
    """
    check_is_fitted(pipeline)
    signature = _build_schema_only_signature(feature_cols, task_type) if feature_cols else None

    with tempfile.TemporaryDirectory() as tmp_dir:
        model_dir = Path(tmp_dir) / "model"
        mlflow.sklearn.save_model(
            sk_model=pipeline,
            path=str(model_dir),
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            signature=signature,
            pip_requirements=[
                "scikit-learn>=1.5.0",
                "joblib>=1.4.2",
                "pandas>=2.2.0",
                "numpy>=1.26.0",
                "cloudpickle>=3.0.0",
            ],
            metadata={
                "algorithm": algorithm,
                "task_type": task_type,
                **(model_metadata or {}),
            },
        )
        client.log_artifacts(run_id, str(model_dir), artifact_path="model")

    return f"runs:/{run_id}/model"


def _ensure_registered_model(
    *,
    client: MlflowClient,
    registered_name: str,
    tags: Dict[str, str],
    description: str,
) -> RegisteredModel:
    """
    Fetch or create a registered model without permitting ownership takeover.

    Existing models must already carry the expected autods.user_id tag. Missing
    ownership metadata is treated as unowned and rejected (fail closed).
    """
    expected_owner = str(tags.get("autods.user_id") or "").strip()
    if not expected_owner:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Registered model not found.",
        )

    try:
        model = client.get_registered_model(registered_name)
    except MlflowException as exc:
        # Do not treat connectivity, permission, or server errors as "not found".
        if getattr(exc, "error_code", None) != "RESOURCE_DOES_NOT_EXIST":
            raise

        try:
            return client.create_registered_model(
                name=registered_name,
                tags={key: str(value) for key, value in tags.items()},
                description=description,
            )
        except MlflowException:
            # A concurrent request may have created the name. Fetch it and
            # perform the same ownership check; never assume it is ours.
            model = client.get_registered_model(registered_name)

    existing_tags = dict(model.tags or {})
    existing_owner = str(existing_tags.get("autods.user_id") or "").strip()
    if existing_owner != expected_owner:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Registered model not found.",
        )

    # Never rewrite the canonical ownership tag after the model exists.
    for key, value in tags.items():
        if key == "autods.user_id":
            continue
        client.set_registered_model_tag(registered_name, key, str(value))

    return model


def _register_version_as_candidate(
    *,
    client: MlflowClient,
    registered_name: str,
    source_uri: str,
    run_id: str,
    description: str,
    model_tags: Dict[str, str],
    version_tags: Dict[str, str],
    metrics: Dict[str, float],
) -> ModelVersion:
    """
    Register a model artifact version and mark it with the 'candidate' alias.
    Never automatically assigns or overwrites the 'champion' alias.
    """
    _ensure_registered_model(
        client=client,
        registered_name=registered_name,
        tags=model_tags,
        description=description,
    )
    enriched_v_tags = dict(version_tags)
    enriched_v_tags["autods.metrics_json"] = json.dumps(metrics, sort_keys=True)
    enriched_v_tags["autods.created_at"] = datetime.now(timezone.utc).isoformat()

    mv = client.create_model_version(
        name=registered_name,
        source=source_uri,
        run_id=run_id,
        tags=enriched_v_tags,
        description=description,
    )
    client.set_registered_model_alias(registered_name, "candidate", str(mv.version))
    return client.get_model_version(registered_name, str(mv.version))


# ---------------------------------------------------------------------------
# Training & Optuna Integration (called via asyncio.to_thread or worker thread)
# ---------------------------------------------------------------------------


def track_baseline_model_run_sync(
    *,
    user_id: Optional[int],
    user_uuid: Optional[str],
    dataset_uuid: str,
    model_uuid: str,
    algorithm: str,
    task_type: str,
    target_column: str,
    pipeline: Any,
    feature_cols: List[str],
    hyperparameters: Dict[str, Any],
    metrics: Dict[str, Any],
    training_duration: float,
    metadata_info: Dict[str, Any],
    preprocessing_actions: Optional[List[Dict[str, Any]]] = None,
    is_best: bool = False,
) -> Dict[str, Any]:
    """
    Log a completed baseline model training run, fitted Pipeline artifact, and
    register the model version as a 'candidate' in MLflow Registry.

    All failures are caught and converted to safe metadata so baseline training
    and joblib artifact persistence are never disrupted.
    """
    settings = get_settings()
    if not settings.MLFLOW_ENABLED:
        return {"mlflow_tracking_status": "disabled"}

    run_id: Optional[str] = None
    client: Optional[MlflowClient] = None
    try:
        client = _create_client()
        exp_name = get_experiment_name(task_type)
        exp_id = _get_or_create_experiment(client, exp_name)

        now_iso = datetime.now(timezone.utc).isoformat()
        git_sha = _get_git_commit_sha()
        algo_slug = algorithm.lower().replace(" ", "_")
        run_name = f"baseline_{algo_slug}_{str(model_uuid)[:8]}"

        tags: Dict[str, str] = {
            "autods.dataset_uuid": str(dataset_uuid),
            "autods.model_uuid": str(model_uuid),
            "autods.task_type": task_type,
            "autods.target_column": target_column,
            "autods.algorithm": algorithm,
            "autods.run_kind": "baseline_training",
            "autods.is_best": "true" if is_best else "false",
            "autods.executed_at": now_iso,
            "autods.app_version": settings.APP_VERSION,
        }
        if user_id is not None:
            tags["autods.user_id"] = str(user_id)
        if user_uuid:
            tags["autods.user_uuid"] = str(user_uuid)
        if git_sha:
            tags["autods.git_commit"] = git_sha

        run = client.create_run(experiment_id=exp_id, run_name=run_name, tags=tags)
        run_id = str(run.info.run_id)

        action_names = [
            str(a.get("action") or a.get("id") or a) for a in (preprocessing_actions or [])
        ]
        eval_method = metadata_info.get("evaluation_method", {}) or {}
        raw_params: Dict[str, Any] = {
            "algorithm": algorithm,
            "task_type": task_type,
            "target_column": target_column,
            "test_size": 0.2,
            "split_method": eval_method.get("split")
            or metadata_info.get("split_method", "80/20 Split"),
            "cv_method": eval_method.get("cv") or metadata_info.get("cv_method", "None"),
            "cv_n_splits": metadata_info.get("cv_n_splits", 0),
            "feature_count": len(feature_cols),
            "train_rows": metadata_info.get("train_rows"),
            "test_rows": metadata_info.get("test_rows"),
            "pipeline_steps": ",".join(
                metadata_info.get("pipeline_steps", ["imputer", "scaler", "model"])
            ),
            "preprocessing_actions": action_names or ["default"],
        }
        for hp_k, hp_v in (hyperparameters or {}).items():
            raw_params[f"hp.{hp_k}"] = hp_v

        params_list = [Param(k[:250], _truncate_param(v)) for k, v in raw_params.items()]

        norm_metrics = _normalize_metrics(task_type, metrics)
        norm_metrics["training_duration_seconds"] = float(round(training_duration, 4))
        ts_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        metrics_list = [Metric(k, float(v), ts_ms, 0) for k, v in norm_metrics.items()]

        client.log_batch(run_id=run_id, metrics=metrics_list[:1000], params=params_list[:100])

        model_uri = _log_fitted_sklearn_pipeline(
            client=client,
            run_id=run_id,
            pipeline=pipeline,
            feature_cols=feature_cols,
            task_type=task_type,
            algorithm=algorithm,
            model_metadata={
                "model_uuid": str(model_uuid),
                "dataset_uuid": str(dataset_uuid),
                "source_kind": "baseline_training",
            },
        )

        reg_name = build_registered_model_name(task_type, algorithm, model_uuid)
        model_tags = {
            "autods.dataset_uuid": str(dataset_uuid),
            "autods.model_uuid": str(model_uuid),
            "autods.task_type": task_type,
            "autods.algorithm": algorithm,
            "autods.target_column": target_column,
        }
        if user_id is not None:
            model_tags["autods.user_id"] = str(user_id)
        if user_uuid:
            model_tags["autods.user_uuid"] = str(user_uuid)

        version_tags = {
            **model_tags,
            "autods.run_id": run_id,
            "autods.source_kind": "baseline_training",
            "autods.is_best": "true" if is_best else "false",
        }
        mv = _register_version_as_candidate(
            client=client,
            registered_name=reg_name,
            source_uri=model_uri,
            run_id=run_id,
            description=f"{algorithm} ({task_type}) for dataset {dataset_uuid} [baseline]",
            model_tags=model_tags,
            version_tags=version_tags,
            metrics=norm_metrics,
        )

        client.set_tag(run_id, "autods.registered_model_name", reg_name)
        client.set_tag(run_id, "autods.model_version", str(mv.version))
        client.set_terminated(run_id, status="FINISHED")

        return {
            "mlflow_tracking_status": "logged",
            "mlflow_experiment_id": exp_id,
            "mlflow_experiment_name": exp_name,
            "mlflow_run_id": run_id,
            "mlflow_registered_model_name": reg_name,
            "mlflow_model_version": str(mv.version),
            "mlflow_model_uri": f"models:/{reg_name}/{mv.version}",
            "mlflow_artifact_uri": model_uri,
            "mlflow_last_error": None,
        }
    except MLflowUnavailableError as exc:
        err_msg = _sanitize_text(f"{type(exc).__name__}: {exc}")
        logger.warning(
            "MLflow tracking server unavailable (training preserved): model_uuid=%s error=%s",
            model_uuid,
            err_msg,
        )
        return {
            "mlflow_tracking_status": "unavailable",
            "mlflow_run_id": None,
            "mlflow_last_error": err_msg,
        }
    except Exception as exc:
        err_msg = _sanitize_text(f"{type(exc).__name__}: {exc}")
        logger.warning(
            "MLflow baseline tracking failed cleanly (training preserved): model_uuid=%s error=%s",
            model_uuid,
            err_msg,
        )
        if client is not None and run_id is not None:
            try:
                client.set_tag(run_id, "autods.error", err_msg[:250])
                client.set_terminated(run_id, status="FAILED")
            except Exception:
                pass
        return {
            "mlflow_tracking_status": "failed",
            "mlflow_run_id": run_id,
            "mlflow_last_error": err_msg,
        }


class OptunaMLflowTracker:
    """
    Thread-confined MLflow tracker for one Optuna optimization study.

    Instantiated and used strictly inside the synchronous Optuna worker thread
    (never shared across threads or holding async DB connections). Ensures parent
    and child runs are always terminated cleanly even on exceptions or failures.
    """

    def __init__(
        self,
        *,
        user_id: Optional[int],
        user_uuid: Optional[str],
        dataset_uuid: str,
        model_uuid: str,
        algorithm: str,
        task_type: str,
        target_column: str,
        n_trials: int,
        opt_metric: str,
    ) -> None:
        self.user_id = user_id
        self.user_uuid = user_uuid
        self.dataset_uuid = str(dataset_uuid)
        self.model_uuid = str(model_uuid)
        self.algorithm = algorithm
        self.task_type = task_type
        self.target_column = target_column
        self.n_trials = int(n_trials)
        self.opt_metric = opt_metric

        self.client: Optional[MlflowClient] = None
        self.experiment_id: Optional[str] = None
        self.experiment_name: Optional[str] = None
        self.parent_run_id: Optional[str] = None
        self.enabled = False
        self.last_error: Optional[str] = None
        self._closed = False

    def start_parent_run(
        self,
        *,
        feature_count: int,
        train_rows: int,
        test_rows: int,
        cv_method: str,
    ) -> None:
        """Start the parent MLflow run for an Optuna study if MLflow is enabled and reachable."""
        settings = get_settings()
        if not settings.MLFLOW_ENABLED:
            return
        try:
            self.client = _create_client()
            self.experiment_name = get_experiment_name(self.task_type)
            self.experiment_id = _get_or_create_experiment(self.client, self.experiment_name)

            algo_slug = self.algorithm.lower().replace(" ", "_")
            run_name = f"optuna_{algo_slug}_{self.model_uuid[:8]}"
            tags: Dict[str, str] = {
                "autods.dataset_uuid": self.dataset_uuid,
                "autods.model_uuid": self.model_uuid,
                "autods.task_type": self.task_type,
                "autods.target_column": self.target_column,
                "autods.algorithm": self.algorithm,
                "autods.run_kind": "optuna_tuning",
                "autods.executed_at": datetime.now(timezone.utc).isoformat(),
                "autods.app_version": settings.APP_VERSION,
            }
            if self.user_id is not None:
                tags["autods.user_id"] = str(self.user_id)
            if self.user_uuid:
                tags["autods.user_uuid"] = str(self.user_uuid)
            git_sha = _get_git_commit_sha()
            if git_sha:
                tags["autods.git_commit"] = git_sha

            run = self.client.create_run(
                experiment_id=self.experiment_id,
                run_name=run_name,
                tags=tags,
            )
            self.parent_run_id = str(run.info.run_id)
            self.enabled = True

            init_params = [
                Param("algorithm", self.algorithm),
                Param("task_type", self.task_type),
                Param("target_column", self.target_column),
                Param("n_trials", str(self.n_trials)),
                Param("optimization_metric", self.opt_metric),
                Param("sampler", "TPESampler(seed=42)"),
                Param("pruner", "MedianPruner(n_startup_trials=5, n_warmup_steps=1)"),
                Param("direction", "maximize"),
                Param("feature_count", str(feature_count)),
                Param("train_rows", str(train_rows)),
                Param("test_rows", str(test_rows)),
                Param("cv_method", _truncate_param(cv_method)),
            ]
            self.client.log_batch(run_id=self.parent_run_id, params=init_params)
        except Exception as exc:
            self.enabled = False
            self.last_error = _sanitize_text(f"{type(exc).__name__}: {exc}")
            logger.warning(
                "MLflow parent Optuna run initialization skipped cleanly: "
                "model_uuid=%s error=%s",
                self.model_uuid,
                self.last_error,
            )

    def log_trial(
        self,
        *,
        trial_number: int,
        state: str,
        score: Optional[float],
        params: Dict[str, Any],
        duration_seconds: Optional[float],
    ) -> None:
        """Create and terminate one nested child MLflow run for an Optuna trial."""
        if (
            not self.enabled
            or self.client is None
            or self.parent_run_id is None
            or self.experiment_id is None
        ):
            return
        child_run_id: Optional[str] = None
        try:
            child_tags: Dict[str, str] = {
                "mlflow.parentRunId": self.parent_run_id,
                "autods.dataset_uuid": self.dataset_uuid,
                "autods.model_uuid": self.model_uuid,
                "autods.task_type": self.task_type,
                "autods.algorithm": self.algorithm,
                "autods.run_kind": "optuna_trial",
                "autods.trial_number": str(trial_number),
                "autods.trial_state": state,
            }
            if self.user_id is not None:
                child_tags["autods.user_id"] = str(self.user_id)
            if self.user_uuid:
                child_tags["autods.user_uuid"] = str(self.user_uuid)

            child = self.client.create_run(
                experiment_id=self.experiment_id,
                run_name=f"trial_{trial_number:03d}_{state.lower()}",
                tags=child_tags,
            )
            child_run_id = str(child.info.run_id)

            trial_params = [Param("trial_number", str(trial_number)), Param("trial_state", state)]
            for pk, pv in (params or {}).items():
                trial_params.append(Param(str(pk)[:250], _truncate_param(pv)))

            ts_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
            trial_metrics: List[Metric] = []
            parent_metrics: List[Metric] = []
            safe_score = _safe_float(score)
            if safe_score is not None:
                trial_metrics.append(Metric("objective_score", safe_score, ts_ms, 0))
                parent_metrics.append(
                    Metric("trial_objective_score", safe_score, ts_ms, int(trial_number))
                )
            safe_dur = _safe_float(duration_seconds)
            if safe_dur is not None:
                trial_metrics.append(Metric("duration_seconds", safe_dur, ts_ms, 0))

            self.client.log_batch(
                run_id=child_run_id, metrics=trial_metrics, params=trial_params[:100]
            )
            if parent_metrics:
                self.client.log_batch(run_id=self.parent_run_id, metrics=parent_metrics)

            mlflow_status = (
                "FINISHED" if state == "COMPLETE" else "KILLED" if state == "PRUNED" else "FAILED"
            )
            self.client.set_terminated(child_run_id, status=mlflow_status)
        except Exception as exc:
            self.last_error = _sanitize_text(f"{type(exc).__name__}: {exc}")
            logger.warning(
                "MLflow Optuna trial logging failed cleanly: model_uuid=%s trial=%d error=%s",
                self.model_uuid,
                trial_number,
                self.last_error,
            )
            if child_run_id is not None and self.client is not None:
                try:
                    self.client.set_terminated(child_run_id, status="FAILED")
                except Exception:
                    pass

    def finalize_success(
        self,
        *,
        best_trial_number: int,
        best_cv_score: float,
        best_params: Dict[str, Any],
        tune_duration: float,
        final_fit_duration: float,
        total_trials: int,
        trial_counts: Dict[str, int],
        baseline_score: Optional[float],
        tuned_score: Optional[float],
        improved: bool,
        tuned_metrics: Dict[str, Any],
        baseline_metrics: Optional[Dict[str, Any]] = None,
        final_pipeline: Any = None,
        baseline_model_path: Optional[str] = None,
        feature_cols: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Log final Optuna comparison metrics/params on parent run and register
        ONLY the winning artifact (tuned model if improved, retained baseline otherwise).
        """
        settings = get_settings()
        if not settings.MLFLOW_ENABLED:
            return {"mlflow_tracking_status": "disabled"}

        if not self.enabled or self.client is None or self.parent_run_id is None:
            return {
                "mlflow_tuning_status": "failed",
                "mlflow_last_error": self.last_error or "MLflow unavailable during tuning.",
            }

        try:
            selected_artifact = "tuned" if improved else "baseline"
            ts_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

            summary_params = [
                Param("best_trial_number", str(best_trial_number)),
                Param("tuning_improved", "true" if improved else "false"),
                Param("selected_artifact", selected_artifact),
                Param("total_trials_executed", str(total_trials)),
            ]
            for pk, pv in (best_params or {}).items():
                summary_params.append(Param(f"best.{pk}"[:250], _truncate_param(pv)))

            summary_metrics: Dict[str, float] = {
                "tuning_duration_seconds": float(round(tune_duration, 4)),
                "final_fit_duration_seconds": float(round(final_fit_duration, 4)),
                "complete_trials": float(trial_counts.get("complete", 0)),
                "pruned_trials": float(trial_counts.get("pruned", 0)),
                "failed_trials": float(trial_counts.get("fail", 0)),
                "best_trial_number": float(best_trial_number),
                "tuning_improved": 1.0 if improved else 0.0,
            }
            if _safe_float(best_cv_score) is not None:
                summary_metrics["best_cv_score"] = float(best_cv_score)
            if _safe_float(baseline_score) is not None:
                summary_metrics["baseline_holdout_score"] = float(baseline_score)  # type: ignore[arg-type]
            if _safe_float(tuned_score) is not None:
                summary_metrics["tuned_holdout_score"] = float(tuned_score)  # type: ignore[arg-type]

            norm_tuned = _normalize_metrics(self.task_type, tuned_metrics)
            for mk, mval in norm_tuned.items():
                summary_metrics[f"tuned_{mk}"] = mval

            metrics_list = [Metric(k, float(v), ts_ms, 0) for k, v in summary_metrics.items()]
            self.client.log_batch(
                run_id=self.parent_run_id,
                metrics=metrics_list[:1000],
                params=summary_params[:100],
            )

            self.client.set_tag(
                self.parent_run_id, "autods.tuning_improved", "true" if improved else "false"
            )
            self.client.set_tag(self.parent_run_id, "autods.selected_artifact", selected_artifact)

            reg_name = build_registered_model_name(self.task_type, self.algorithm, self.model_uuid)
            model_tags = {
                "autods.dataset_uuid": self.dataset_uuid,
                "autods.model_uuid": self.model_uuid,
                "autods.task_type": self.task_type,
                "autods.algorithm": self.algorithm,
                "autods.target_column": self.target_column,
            }
            if self.user_id is not None:
                model_tags["autods.user_id"] = str(self.user_id)
            if self.user_uuid:
                model_tags["autods.user_uuid"] = str(self.user_uuid)

            registered_version: Optional[str] = None
            model_uri: Optional[str] = None

            safe_features = list(feature_cols or [])
            if improved:
                artifact_uri = _log_fitted_sklearn_pipeline(
                    client=self.client,
                    run_id=self.parent_run_id,
                    pipeline=final_pipeline,
                    feature_cols=safe_features,
                    task_type=self.task_type,
                    algorithm=self.algorithm,
                    model_metadata={
                        "model_uuid": self.model_uuid,
                        "dataset_uuid": self.dataset_uuid,
                        "source_kind": "optuna_tuned",
                        "best_trial_number": best_trial_number,
                    },
                )
                mv = _register_version_as_candidate(
                    client=self.client,
                    registered_name=reg_name,
                    source_uri=artifact_uri,
                    run_id=self.parent_run_id,
                    description=(
                        f"{self.algorithm} ({self.task_type}) Optuna tuned model "
                        f"(trial #{best_trial_number}, improved=True)"
                    ),
                    model_tags=model_tags,
                    version_tags={
                        **model_tags,
                        "autods.run_id": self.parent_run_id,
                        "autods.source_kind": "optuna_tuned",
                        "autods.best_trial_number": str(best_trial_number),
                    },
                    metrics=norm_tuned,
                )
                registered_version = str(mv.version)
                model_uri = f"models:/{reg_name}/{registered_version}"
            else:
                # Retain baseline: register baseline artifact if no registry version exists yet
                existing_versions = _fetch_all_model_versions(self.client, reg_name)
                if (
                    not existing_versions
                    and baseline_model_path
                    and Path(baseline_model_path).exists()
                ):
                    baseline_pipe = joblib.load(baseline_model_path)
                    norm_baseline = _normalize_metrics(self.task_type, baseline_metrics)
                    artifact_uri = _log_fitted_sklearn_pipeline(
                        client=self.client,
                        run_id=self.parent_run_id,
                        pipeline=baseline_pipe,
                        feature_cols=safe_features,
                        task_type=self.task_type,
                        algorithm=self.algorithm,
                        model_metadata={
                            "model_uuid": self.model_uuid,
                            "dataset_uuid": self.dataset_uuid,
                            "source_kind": "baseline_retained",
                        },
                    )
                    mv = _register_version_as_candidate(
                        client=self.client,
                        registered_name=reg_name,
                        source_uri=artifact_uri,
                        run_id=self.parent_run_id,
                        description=(
                            f"{self.algorithm} ({self.task_type}) retained baseline artifact"
                        ),
                        model_tags=model_tags,
                        version_tags={
                            **model_tags,
                            "autods.run_id": self.parent_run_id,
                            "autods.source_kind": "baseline_retained",
                        },
                        metrics=norm_baseline or summary_metrics,
                    )
                    registered_version = str(mv.version)
                    model_uri = f"models:/{reg_name}/{registered_version}"
                elif existing_versions:
                    latest_v = max(existing_versions, key=lambda v: int(v.version))
                    registered_version = str(latest_v.version)
                    model_uri = f"models:/{reg_name}/{registered_version}"

            if registered_version:
                self.client.set_tag(self.parent_run_id, "autods.registered_model_name", reg_name)
                self.client.set_tag(self.parent_run_id, "autods.model_version", registered_version)

            self.client.set_terminated(self.parent_run_id, status="FINISHED")
            self._closed = True

            out: Dict[str, Any] = {
                "mlflow_tuning_status": "logged",
                "mlflow_tuning_run_id": self.parent_run_id,
                "mlflow_experiment_id": self.experiment_id,
                "mlflow_experiment_name": self.experiment_name,
                "mlflow_last_error": None,
            }
            if registered_version and model_uri:
                out["mlflow_registered_model_name"] = reg_name
                out["mlflow_model_version"] = registered_version
                out["mlflow_model_uri"] = model_uri
            return out
        except Exception as exc:
            err_msg = _sanitize_text(f"{type(exc).__name__}: {exc}")
            self.last_error = err_msg
            logger.warning(
                "MLflow Optuna finalization failed cleanly: model_uuid=%s error=%s",
                self.model_uuid,
                err_msg,
            )
            self.finalize_failure(error_message=err_msg)
            return {
                "mlflow_tuning_status": "failed",
                "mlflow_tuning_run_id": self.parent_run_id,
                "mlflow_last_error": err_msg,
            }

    def finalize_failure(self, error_message: Optional[str] = None) -> None:
        """Close the parent MLflow run cleanly as FAILED if still open."""
        if self._closed or self.client is None or self.parent_run_id is None:
            return
        try:
            if error_message:
                self.client.set_tag(
                    self.parent_run_id,
                    "autods.error",
                    _sanitize_text(error_message, max_len=250),
                )
            self.client.set_terminated(self.parent_run_id, status="FAILED")
        except Exception as exc:
            logger.warning(
                "Failed to terminate failed MLflow parent run %s: %s",
                self.parent_run_id,
                _sanitize_text(str(exc)),
            )
        finally:
            self._closed = True


# ---------------------------------------------------------------------------
# Experiment Querying & Model Registry Read/Alias Operations (Sync Workers)
# ---------------------------------------------------------------------------


def _run_to_summary(run: Run) -> ExperimentRunSummary:
    tags = dict(run.data.tags or {})
    metrics = {
        k: float(v) for k, v in (run.data.metrics or {}).items() if _safe_float(v) is not None
    }
    task_type = tags.get("autods.task_type")
    run_kind = tags.get("autods.run_kind", "baseline_training")

    primary_name: Optional[str] = None
    primary_val: Optional[float] = None
    if run_kind == "optuna_tuning":
        primary_name = "best_cv_score" if "best_cv_score" in metrics else "tuned_holdout_score"
        primary_val = metrics.get(primary_name)
    elif run_kind == "optuna_trial":
        primary_name = "objective_score"
        primary_val = metrics.get("objective_score")
    else:
        for cand in ("f1_score", "accuracy", "rmse", "r2", "cv_score"):
            if cand in metrics:
                primary_name = cand
                primary_val = metrics[cand]
                break

    duration: Optional[float] = None
    if run.info.start_time and run.info.end_time and run.info.end_time >= run.info.start_time:
        duration = round((run.info.end_time - run.info.start_time) / 1000.0, 3)
    elif "training_duration_seconds" in metrics:
        duration = metrics["training_duration_seconds"]
    elif "tuning_duration_seconds" in metrics:
        duration = metrics["tuning_duration_seconds"]

    return ExperimentRunSummary(
        run_id=str(run.info.run_id),
        experiment_id=str(run.info.experiment_id),
        run_name=tags.get("mlflow.runName") or run.info.run_name,
        run_kind=run_kind,
        status=str(run.info.status),
        algorithm=tags.get("autods.algorithm"),
        task_type=task_type,
        target_column=tags.get("autods.target_column"),
        dataset_uuid=tags.get("autods.dataset_uuid"),
        model_uuid=tags.get("autods.model_uuid"),
        parent_run_id=tags.get("mlflow.parentRunId"),
        primary_metric_name=primary_name,
        primary_metric_value=primary_val,
        metrics=metrics,
        duration_seconds=duration,
        start_time=_ms_to_iso(run.info.start_time),
        end_time=_ms_to_iso(run.info.end_time),
        artifact_uri=_sanitize_text(str(run.info.artifact_uri or ""))
        if run.info.artifact_uri
        else None,
    )


def _fetch_all_user_runs_for_experiment(
    client: MlflowClient,
    experiment_id: str,
    user_id: int,
) -> List[Run]:
    """Fetch runs in an experiment owned strictly by user_id."""
    filter_str = f"tags.`autods.user_id` = '{int(user_id)}'"
    runs: List[Run] = []
    page_token: Optional[str] = None
    while True:
        batch = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=filter_str,
            max_results=500,
            order_by=["attributes.start_time DESC"],
            page_token=page_token,
        )
        runs.extend(batch)
        page_token = getattr(batch, "token", None)
        if not page_token or len(runs) >= 2000:
            break
    return runs


def _list_experiments_sync(user_id: int) -> ExperimentListResponse:
    settings = get_settings()
    if not settings.MLFLOW_ENABLED:
        return ExperimentListResponse(
            mlflow_enabled=False,
            mlflow_available=False,
            tracking_uri_configured=bool(settings.MLFLOW_TRACKING_URI),
            message="MLflow integration is disabled (MLFLOW_ENABLED=false).",
            experiments=[],
        )
    try:
        client = _create_client()
        raw_experiments = list(client.search_experiments())
    except Exception as exc:
        return ExperimentListResponse(
            mlflow_enabled=True,
            mlflow_available=False,
            tracking_uri_configured=bool(settings.MLFLOW_TRACKING_URI),
            message=_sanitize_text(str(exc)),
            experiments=[],
        )

    prefix = f"{(settings.MLFLOW_EXPERIMENT_PREFIX or 'autods').strip('-')}-"
    summaries: List[ExperimentSummary] = []

    for exp in raw_experiments:
        if not str(exp.name).startswith(prefix):
            continue
        user_runs = _fetch_all_user_runs_for_experiment(client, str(exp.experiment_id), user_id)
        if not user_runs:
            continue
        top_level_runs = [
            r for r in user_runs if (r.data.tags or {}).get("autods.run_kind") != "optuna_trial"
        ]
        model_types = sorted(
            {
                str(r.data.tags.get("autods.algorithm"))
                for r in top_level_runs
                if r.data.tags and r.data.tags.get("autods.algorithm")
            }
        )
        dataset_uuids = sorted(
            {
                str(r.data.tags.get("autods.dataset_uuid"))
                for r in top_level_runs
                if r.data.tags and r.data.tags.get("autods.dataset_uuid")
            }
        )
        latest_run = top_level_runs[0] if top_level_runs else (user_runs[0] if user_runs else None)

        best_metric_name: Optional[str] = None
        best_metric_value: Optional[float] = None
        is_cls = "classification" in str(exp.name).casefold()
        metric_key = "f1_score" if is_cls else "rmse"
        metric_candidates: List[Tuple[str, float]] = []
        for run in top_level_runs:
            run_metrics = run.data.metrics or {}
            # Include both baseline metrics and the tuned holdout metric logged by
            # Optuna parent runs. Keep the winning key so the UI can identify its source.
            for candidate_key in (metric_key, f"tuned_{metric_key}"):
                candidate_value = _safe_float(run_metrics.get(candidate_key))
                if candidate_value is not None:
                    metric_candidates.append((candidate_key, candidate_value))
        if metric_candidates:
            best_metric_name, best_metric_value = (
                max(metric_candidates, key=lambda item: item[1])
                if is_cls
                else min(metric_candidates, key=lambda item: item[1])
            )

        summaries.append(
            ExperimentSummary(
                experiment_id=str(exp.experiment_id),
                name=str(exp.name),
                lifecycle_stage=str(exp.lifecycle_stage),
                run_count=len(top_level_runs),
                latest_run_time=_ms_to_iso(latest_run.info.start_time) if latest_run else None,
                model_types=model_types,
                dataset_uuids=dataset_uuids,
                best_metric_name=best_metric_name,
                best_metric_value=best_metric_value,
                latest_status=str(latest_run.info.status) if latest_run else None,
                tags={str(k): _sanitize_text(str(v)) for k, v in (exp.tags or {}).items()},
            )
        )

    return ExperimentListResponse(
        mlflow_enabled=True,
        mlflow_available=True,
        tracking_uri_configured=True,
        experiments=summaries,
    )


def _get_experiment_sync(experiment_id: str, user_id: int) -> ExperimentSummary:
    resp = _list_experiments_sync(user_id)
    if not resp.mlflow_available:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=resp.message or "MLflow tracking service is unavailable.",
        )
    for exp in resp.experiments:
        if exp.experiment_id == experiment_id:
            return exp
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experiment not found.")


def _list_experiment_runs_sync(
    *,
    experiment_id: str,
    user_id: int,
    page: int,
    page_size: int,
    include_trials: bool,
    dataset_uuid: Optional[str],
    algorithm: Optional[str],
) -> ExperimentRunListResponse:
    try:
        client = _create_client()
        exp = client.get_experiment(experiment_id)
    except MLflowUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except MlflowException:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experiment not found.")

    prefix = f"{(get_settings().MLFLOW_EXPERIMENT_PREFIX or 'autods').strip('-')}-"
    if exp is None or not str(exp.name).startswith(prefix):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experiment not found.")

    user_runs = _fetch_all_user_runs_for_experiment(client, experiment_id, user_id)
    if not user_runs:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experiment not found.")
    filtered: List[Run] = []
    for r in user_runs:
        tags = dict(r.data.tags or {})
        if not include_trials and tags.get("autods.run_kind") == "optuna_trial":
            continue
        if dataset_uuid and tags.get("autods.dataset_uuid") != dataset_uuid:
            continue
        if algorithm and tags.get("autods.algorithm") != algorithm:
            continue
        filtered.append(r)

    total = len(filtered)
    start = (page - 1) * page_size
    page_runs = filtered[start : start + page_size]

    return ExperimentRunListResponse(
        experiment_id=str(exp.experiment_id),
        experiment_name=str(exp.name),
        total=total,
        page=page,
        page_size=page_size,
        runs=[_run_to_summary(r) for r in page_runs],
    )


def _get_run_detail_sync(run_id: str, user_id: int) -> ExperimentRunDetail:
    try:
        client = _create_client()
        run = client.get_run(run_id)
    except MLflowUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except MlflowException:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")

    tags = dict(run.data.tags or {})
    if tags.get("autods.user_id") != str(user_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")

    summary = _run_to_summary(run)
    params = {str(k): str(v) for k, v in (run.data.params or {}).items()}
    sanitized_tags = {str(k): _sanitize_text(str(v)) for k, v in tags.items()}

    artifacts: List[str] = []
    try:
        artifacts = [a.path for a in client.list_artifacts(run_id)]
    except Exception:
        artifacts = []

    child_trials: List[TrialRunSummary] = []
    if tags.get("autods.run_kind") == "optuna_tuning":
        try:
            filter_str = (
                f"tags.`mlflow.parentRunId` = '{run_id}' "
                f"and tags.`autods.user_id` = '{int(user_id)}'"
            )
            child_runs = client.search_runs(
                experiment_ids=[str(run.info.experiment_id)],
                filter_string=filter_str,
                max_results=500,
            )
            for cr in child_runs:
                ctags = dict(cr.data.tags or {})
                cparams = dict(cr.data.params or {})
                cmetrics = dict(cr.data.metrics or {})
                t_num_raw = ctags.get("autods.trial_number") or cparams.get("trial_number")
                t_num = int(t_num_raw) if t_num_raw and str(t_num_raw).isdigit() else None
                child_trials.append(
                    TrialRunSummary(
                        run_id=str(cr.info.run_id),
                        trial_number=t_num,
                        state=ctags.get("autods.trial_state", cr.info.status),
                        objective_score=_safe_float(cmetrics.get("objective_score")),
                        duration_seconds=_safe_float(cmetrics.get("duration_seconds")),
                        params={
                            str(pk): str(pv)
                            for pk, pv in cparams.items()
                            if pk not in ("trial_number", "trial_state")
                        },
                    )
                )
            child_trials.sort(
                key=lambda t: t.trial_number if t.trial_number is not None else 999999
            )
        except Exception:
            child_trials = []

    tuning_summary: Optional[Dict[str, Any]] = None
    if tags.get("autods.run_kind") == "optuna_tuning":
        tuning_summary = {
            "best_trial_number": int(params["best_trial_number"])
            if params.get("best_trial_number", "").isdigit()
            else None,
            "best_cv_score": summary.metrics.get("best_cv_score"),
            "baseline_holdout_score": summary.metrics.get("baseline_holdout_score"),
            "tuned_holdout_score": summary.metrics.get("tuned_holdout_score"),
            "improved": params.get("tuning_improved") == "true",
            "selected_artifact": params.get("selected_artifact"),
            "complete_trials": int(summary.metrics.get("complete_trials", 0)),
            "pruned_trials": int(summary.metrics.get("pruned_trials", 0)),
            "failed_trials": int(summary.metrics.get("failed_trials", 0)),
        }

    return ExperimentRunDetail(
        **summary.model_dump(),
        params=params,
        tags=sanitized_tags,
        artifacts=artifacts,
        registered_model_name=tags.get("autods.registered_model_name"),
        registered_model_version=tags.get("autods.model_version"),
        tuning_summary=tuning_summary,
        child_trials=child_trials,
    )


def _version_to_schema(mv: ModelVersion, alias_map: Dict[str, str]) -> ModelVersionInfo:
    v_str = str(mv.version)
    v_tags = {str(k): _sanitize_text(str(v)) for k, v in (mv.tags or {}).items()}
    metrics: Dict[str, float] = {}
    if v_tags.get("autods.metrics_json"):
        try:
            loaded = json.loads(v_tags["autods.metrics_json"])
            if isinstance(loaded, dict):
                metrics = {
                    str(mk): float(mval)
                    for mk, mval in loaded.items()
                    if _safe_float(mval) is not None
                }
        except Exception:
            metrics = {}

    aliases = sorted(
        {a for a in (getattr(mv, "aliases", None) or [])}
        | {alias for alias, target_v in alias_map.items() if str(target_v) == v_str}
    )

    return ModelVersionInfo(
        name=str(mv.name),
        version=v_str,
        status=str(mv.status),
        run_id=str(mv.run_id) if mv.run_id else None,
        source=_sanitize_text(str(mv.source)) if mv.source else None,
        model_uri=f"models:/{mv.name}/{v_str}",
        description=mv.description,
        aliases=aliases,
        tags={k: v for k, v in v_tags.items() if k != "autods.metrics_json"},
        metrics=metrics,
        algorithm=v_tags.get("autods.algorithm"),
        task_type=v_tags.get("autods.task_type"),
        dataset_uuid=v_tags.get("autods.dataset_uuid"),
        model_uuid=v_tags.get("autods.model_uuid"),
        creation_timestamp=_ms_to_iso(mv.creation_timestamp),
        last_updated_timestamp=_ms_to_iso(mv.last_updated_timestamp),
    )


def _fetch_all_registered_models(
    client: MlflowClient,
    *,
    filter_string: Optional[str] = None,
    page_size: int = 500,
) -> List[RegisteredModel]:
    """Fetch every matching registered model using MLflow's page-token API."""
    models: List[RegisteredModel] = []
    page_token: Optional[str] = None
    while True:
        page = client.search_registered_models(
            filter_string=filter_string,
            max_results=page_size,
            page_token=page_token,
        )
        models.extend(page)
        page_token = getattr(page, "token", None)
        if not page_token:
            break
    return models


def _fetch_all_model_versions(
    client: MlflowClient,
    model_name: str,
    *,
    page_size: int = 500,
) -> List[ModelVersion]:
    """Fetch every version for one registered model using MLflow pagination."""
    versions: List[ModelVersion] = []
    page_token: Optional[str] = None
    while True:
        page = client.search_model_versions(
            filter_string=f"name='{model_name}'",
            max_results=page_size,
            page_token=page_token,
        )
        versions.extend(page)
        page_token = getattr(page, "token", None)
        if not page_token:
            break
    return versions


def _list_registered_models_sync(user_id: int) -> RegisteredModelListResponse:
    settings = get_settings()
    if not settings.MLFLOW_ENABLED:
        return RegisteredModelListResponse(
            mlflow_enabled=False,
            mlflow_available=False,
            message="MLflow integration is disabled (MLFLOW_ENABLED=false).",
            models=[],
        )
    try:
        client = _create_client()
        raw_models = _fetch_all_registered_models(
            client,
            filter_string=f"tags.`autods.user_id` = '{int(user_id)}'",
        )
    except Exception as exc:
        return RegisteredModelListResponse(
            mlflow_enabled=True,
            mlflow_available=False,
            message=_sanitize_text(str(exc)),
            models=[],
        )

    summaries: List[RegisteredModelSummary] = []
    for rm in raw_models:
        rm_detail = client.get_registered_model(rm.name)
        tags = dict(rm_detail.tags or {})
        if tags.get("autods.user_id") != str(user_id):
            continue
        aliases = {str(k): str(v) for k, v in (getattr(rm_detail, "aliases", None) or {}).items()}
        versions = _fetch_all_model_versions(client, str(rm_detail.name))
        versions.sort(key=lambda v: int(v.version), reverse=True)
        latest_mv = versions[0] if versions else None
        champion_v = aliases.get("champion")
        selected_mv = next((v for v in versions if str(v.version) == champion_v), latest_mv)
        selected_metrics = (
            _version_to_schema(selected_mv, aliases).metrics if selected_mv is not None else {}
        )

        summaries.append(
            RegisteredModelSummary(
                name=str(rm_detail.name),
                description=rm_detail.description,
                algorithm=tags.get("autods.algorithm"),
                task_type=tags.get("autods.task_type"),
                dataset_uuid=tags.get("autods.dataset_uuid"),
                model_uuid=tags.get("autods.model_uuid"),
                latest_version=str(latest_mv.version) if latest_mv else None,
                champion_version=champion_v,
                aliases=aliases,
                version_count=len(versions),
                metrics=selected_metrics,
                creation_timestamp=_ms_to_iso(rm_detail.creation_timestamp),
                last_updated_timestamp=_ms_to_iso(rm_detail.last_updated_timestamp),
            )
        )

    summaries.sort(key=lambda s: s.last_updated_timestamp or "", reverse=True)
    return RegisteredModelListResponse(
        mlflow_enabled=True,
        mlflow_available=True,
        models=summaries,
    )


def _get_registered_model_detail_sync(model_name: str, user_id: int) -> RegisteredModelDetail:
    try:
        client = _create_client()
        rm = client.get_registered_model(model_name)
    except MLflowUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except MlflowException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Registered model not found."
        )

    tags = dict(rm.tags or {})
    if tags.get("autods.user_id") != str(user_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Registered model not found."
        )

    aliases = {str(k): str(v) for k, v in (getattr(rm, "aliases", None) or {}).items()}
    raw_versions = _fetch_all_model_versions(client, model_name)
    raw_versions.sort(key=lambda v: int(v.version), reverse=True)
    versions = [_version_to_schema(mv, aliases) for mv in raw_versions]

    return RegisteredModelDetail(
        name=str(rm.name),
        description=rm.description,
        algorithm=tags.get("autods.algorithm"),
        task_type=tags.get("autods.task_type"),
        dataset_uuid=tags.get("autods.dataset_uuid"),
        model_uuid=tags.get("autods.model_uuid"),
        champion_version=aliases.get("champion"),
        aliases=aliases,
        tags={
            str(k): _sanitize_text(str(v))
            for k, v in tags.items()
            if k != "autods.promotion_history"
        },
        creation_timestamp=_ms_to_iso(rm.creation_timestamp),
        last_updated_timestamp=_ms_to_iso(rm.last_updated_timestamp),
        versions=versions,
        promotion_history=[],
    )


def _assign_alias_sync(
    *,
    model_name: str,
    version: str,
    alias: str,
    user_id: int,
    user_uuid: str,
) -> Tuple[AliasActionResponse, Optional[str]]:
    normalized_alias = alias.strip().lower()
    if normalized_alias not in ALLOWED_ALIASES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported alias '{alias}'. Allowed aliases: {sorted(ALLOWED_ALIASES)}.",
        )
    if not str(version).isdigit():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Model version must be a positive integer string.",
        )

    try:
        client = _create_client()
        rm = client.get_registered_model(model_name)
    except MLflowUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except MlflowException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Registered model not found."
        )

    tags = dict(rm.tags or {})
    if tags.get("autods.user_id") != str(user_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Registered model not found."
        )

    try:
        mv = client.get_model_version(model_name, str(version))
    except MlflowException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Version '{version}' not found for model '{model_name}'.",
        )

    # Extra guard preventing accidental cross-model mismatch
    if str(mv.name) != model_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Model version does not belong to the requested registered model.",
        )

    existing_aliases = {str(k): str(v) for k, v in (getattr(rm, "aliases", None) or {}).items()}
    previous_champion = existing_aliases.get("champion")

    client.set_registered_model_alias(model_name, normalized_alias, str(version))

    updated_rm = client.get_registered_model(model_name)
    updated_aliases = {
        str(k): str(v) for k, v in (getattr(updated_rm, "aliases", None) or {}).items()
    }
    return (
        AliasActionResponse(
            model_name=model_name,
            version=str(version),
            alias=normalized_alias,
            action="assigned",
            previous_champion_version=previous_champion if normalized_alias == "champion" else None,
            aliases=updated_aliases,
            message=f"Alias '{normalized_alias}' assigned to {model_name} v{version}.",
        ),
        tags.get("autods.model_uuid"),
    )


def _delete_alias_sync(
    *,
    model_name: str,
    version: str,
    alias: str,
    user_id: int,
    user_uuid: str,
) -> Tuple[AliasActionResponse, Optional[str]]:
    normalized_alias = alias.strip().lower()
    if normalized_alias not in ALLOWED_ALIASES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported alias '{alias}'. Allowed aliases: {sorted(ALLOWED_ALIASES)}.",
        )
    if not str(version).isdigit():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Model version must be a positive integer string.",
        )

    try:
        client = _create_client()
        rm = client.get_registered_model(model_name)
    except MLflowUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except MlflowException:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Registered model not found."
        )

    tags = dict(rm.tags or {})
    if tags.get("autods.user_id") != str(user_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Registered model not found."
        )

    existing_aliases = {str(k): str(v) for k, v in (getattr(rm, "aliases", None) or {}).items()}
    if existing_aliases.get(normalized_alias) != str(version):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Alias '{normalized_alias}' is not currently assigned to version '{version}'.",
        )

    client.delete_registered_model_alias(model_name, normalized_alias)

    updated_rm = client.get_registered_model(model_name)
    updated_aliases = {
        str(k): str(v) for k, v in (getattr(updated_rm, "aliases", None) or {}).items()
    }
    return (
        AliasActionResponse(
            model_name=model_name,
            version=str(version),
            alias=normalized_alias,
            action="removed",
            previous_champion_version=str(version) if normalized_alias == "champion" else None,
            aliases=updated_aliases,
            message=f"Alias '{normalized_alias}' removed from {model_name} v{version}.",
        ),
        tags.get("autods.model_uuid"),
    )


def _register_existing_model_sync(
    *,
    user_id: int,
    user_uuid: str,
    dataset_uuid: str,
    model_uuid: str,
    algorithm: str,
    task_type: str,
    target_column: str,
    model_path: str,
    feature_cols: List[str],
    metrics: Dict[str, Any],
    hyperparameters: Dict[str, Any],
    existing_run_id: Optional[str],
) -> Dict[str, Any]:
    """Explicitly register a completed joblib model artifact into MLflow Model Registry."""
    try:
        client = _create_client()
    except MLflowUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))

    p = Path(model_path)
    if not p.exists():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Trained joblib artifact is missing from storage.",
        )

    pipeline = joblib.load(p)
    exp_name = get_experiment_name(task_type)
    exp_id = _get_or_create_experiment(client, exp_name)
    norm_metrics = _normalize_metrics(task_type, metrics)
    reg_name = build_registered_model_name(task_type, algorithm, model_uuid)

    run_id = existing_run_id
    if not run_id:
        tags: Dict[str, str] = {
            "autods.user_id": str(user_id),
            "autods.user_uuid": str(user_uuid),
            "autods.dataset_uuid": str(dataset_uuid),
            "autods.model_uuid": str(model_uuid),
            "autods.task_type": task_type,
            "autods.target_column": target_column,
            "autods.algorithm": algorithm,
            "autods.run_kind": "manual_registration",
            "autods.executed_at": datetime.now(timezone.utc).isoformat(),
        }
        run = client.create_run(
            experiment_id=exp_id,
            run_name=f"register_{algorithm.lower().replace(' ', '_')}_{model_uuid[:8]}",
            tags=tags,
        )
        run_id = str(run.info.run_id)
        ts_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        client.log_batch(
            run_id=run_id,
            metrics=[Metric(k, float(v), ts_ms, 0) for k, v in norm_metrics.items()],
            params=[
                Param(f"hp.{k}"[:250], _truncate_param(v))
                for k, v in (hyperparameters or {}).items()
            ][:100],
        )
        source_uri = _log_fitted_sklearn_pipeline(
            client=client,
            run_id=run_id,
            pipeline=pipeline,
            feature_cols=feature_cols,
            task_type=task_type,
            algorithm=algorithm,
            model_metadata={"model_uuid": model_uuid, "dataset_uuid": dataset_uuid},
        )
        client.set_terminated(run_id, status="FINISHED")
    else:
        # Verify the existing run's ownership and lineage before accessing any
        # artifacts or using it as the source of a registered model version.
        try:
            existing_run = client.get_run(run_id)
        except MlflowException:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="MLflow run not found.",
            )

        run_tags = dict(existing_run.data.tags or {})
        expected_lineage = {
            "autods.user_id": str(user_id),
            "autods.dataset_uuid": str(dataset_uuid),
            "autods.model_uuid": str(model_uuid),
        }
        if any(run_tags.get(key) != value for key, value in expected_lineage.items()):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="MLflow run not found.",
            )

        # Artifact access is permitted only after all ownership/lineage checks.
        existing_artifacts = [artifact.path for artifact in client.list_artifacts(run_id)]
        if "model" in existing_artifacts:
            source_uri = f"runs:/{run_id}/model"
        else:
            source_uri = _log_fitted_sklearn_pipeline(
                client=client,
                run_id=run_id,
                pipeline=pipeline,
                feature_cols=feature_cols,
                task_type=task_type,
                algorithm=algorithm,
                model_metadata={"model_uuid": model_uuid, "dataset_uuid": dataset_uuid},
            )

    model_tags = {
        "autods.user_id": str(user_id),
        "autods.user_uuid": str(user_uuid),
        "autods.dataset_uuid": str(dataset_uuid),
        "autods.model_uuid": str(model_uuid),
        "autods.task_type": task_type,
        "autods.algorithm": algorithm,
        "autods.target_column": target_column,
    }
    mv = _register_version_as_candidate(
        client=client,
        registered_name=reg_name,
        source_uri=source_uri,
        run_id=run_id,
        description=f"{algorithm} ({task_type}) for dataset {dataset_uuid}",
        model_tags=model_tags,
        version_tags={
            **model_tags,
            "autods.run_id": run_id,
            "autods.source_kind": "explicit_registration",
        },
        metrics=norm_metrics,
    )
    return {
        "mlflow_tracking_status": "logged",
        "mlflow_experiment_id": exp_id,
        "mlflow_experiment_name": exp_name,
        "mlflow_run_id": run_id,
        "mlflow_registered_model_name": reg_name,
        "mlflow_model_version": str(mv.version),
        "mlflow_model_uri": f"models:/{reg_name}/{mv.version}",
    }


def get_champion_model_version_sync(model_name: str, user_id: int) -> Optional[ModelVersionInfo]:
    """Retrieve the currently assigned 'champion' ModelVersion for an owned model."""
    detail = _get_registered_model_detail_sync(model_name, user_id)
    if not detail.champion_version:
        return None
    for v in detail.versions:
        if v.version == detail.champion_version:
            return v
    return None


# ---------------------------------------------------------------------------
# Async Wrappers for FastAPI Routers
# ---------------------------------------------------------------------------


async def list_experiments(user_id: int) -> ExperimentListResponse:
    return await asyncio.to_thread(_list_experiments_sync, user_id)


async def get_experiment(experiment_id: str, user_id: int) -> ExperimentSummary:
    return await asyncio.to_thread(_get_experiment_sync, experiment_id, user_id)


async def list_experiment_runs(
    *,
    experiment_id: str,
    user_id: int,
    page: int,
    page_size: int,
    include_trials: bool = False,
    dataset_uuid: Optional[str] = None,
    algorithm: Optional[str] = None,
) -> ExperimentRunListResponse:
    return await asyncio.to_thread(
        _list_experiment_runs_sync,
        experiment_id=experiment_id,
        user_id=user_id,
        page=page,
        page_size=page_size,
        include_trials=include_trials,
        dataset_uuid=dataset_uuid,
        algorithm=algorithm,
    )


async def get_run_detail(run_id: str, user_id: int) -> ExperimentRunDetail:
    return await asyncio.to_thread(_get_run_detail_sync, run_id, user_id)


async def list_registered_models(user_id: int) -> RegisteredModelListResponse:
    return await asyncio.to_thread(_list_registered_models_sync, user_id)


async def get_registered_model_detail(model_name: str, user_id: int) -> RegisteredModelDetail:
    return await asyncio.to_thread(_get_registered_model_detail_sync, model_name, user_id)


async def list_model_versions(model_name: str, user_id: int) -> ModelVersionListResponse:
    detail = await asyncio.to_thread(_get_registered_model_detail_sync, model_name, user_id)
    return ModelVersionListResponse(
        model_name=detail.name,
        champion_version=detail.champion_version,
        versions=detail.versions,
    )


async def assign_model_alias(
    *,
    model_name: str,
    version: str,
    alias: str,
    user_id: int,
    user_uuid: str,
) -> Tuple[AliasActionResponse, Optional[str]]:
    return await asyncio.to_thread(
        _assign_alias_sync,
        model_name=model_name,
        version=version,
        alias=alias,
        user_id=user_id,
        user_uuid=user_uuid,
    )


async def delete_model_alias(
    *,
    model_name: str,
    version: str,
    alias: str,
    user_id: int,
    user_uuid: str,
) -> Tuple[AliasActionResponse, Optional[str]]:
    return await asyncio.to_thread(
        _delete_alias_sync,
        model_name=model_name,
        version=version,
        alias=alias,
        user_id=user_id,
        user_uuid=user_uuid,
    )


async def register_existing_model(**kwargs: Any) -> Dict[str, Any]:
    return await asyncio.to_thread(_register_existing_model_sync, **kwargs)
