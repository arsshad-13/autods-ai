"""Unit tests for Optuna tuning service, lifecycle states, and leakage prevention."""

import asyncio
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock

import joblib
import optuna
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import app.database as app_database
from app.models.dataset_preprocessing import DatasetPreprocessing
from app.models.trained_model import TrainedModel
from app.services import tuning_service


def test_search_spaces_and_controlled_parallelism() -> None:
    """Verify all 6 search spaces instantiate valid estimators and RF enforces n_jobs=1."""
    study = optuna.create_study(direction="maximize")

    lr = tuning_service._suggest_logistic_regression(study.ask())
    assert isinstance(lr, LogisticRegression)

    dt = tuning_service._suggest_decision_tree_classifier(study.ask())
    assert isinstance(dt, DecisionTreeClassifier)

    rf = tuning_service._suggest_random_forest_classifier(study.ask())
    assert isinstance(rf, RandomForestClassifier)
    assert rf.n_jobs == 1

    lin = tuning_service._suggest_linear_regression(study.ask())
    assert isinstance(lin, LinearRegression)

    dtr = tuning_service._suggest_decision_tree_regressor(study.ask())
    assert isinstance(dtr, DecisionTreeRegressor)
    assert dtr.criterion == "squared_error"

    rfr = tuning_service._suggest_random_forest_regressor(study.ask())
    assert isinstance(rfr, RandomForestRegressor)
    assert rfr.criterion == "squared_error"
    assert rfr.n_jobs == 1
    assert rfr.max_features in ("sqrt", "log2", 0.5)


def test_clean_best_params_and_estimator_reconstruction() -> None:
    """Verify best-parameter normalization (including penalty=None) and reconstruction."""
    lr_cleaned = tuning_service._clean_best_params(
        {"solver": "lbfgs", "penalty_lbfgs": None, "C": 2.5, "max_iter": 400},
        "Logistic Regression",
    )
    assert lr_cleaned["penalty"] is None
    assert "penalty_lbfgs" not in lr_cleaned
    lr_est = tuning_service._build_estimator_from_params("Logistic Regression", lr_cleaned)
    assert isinstance(lr_est, LogisticRegression)
    assert lr_est.penalty is None
    assert lr_est.C == 2.5

    dt_cleaned = tuning_service._clean_best_params(
        {"max_depth": 6, "min_samples_split": 4, "min_samples_leaf": 2, "dt_criterion": "entropy"},
        "Decision Tree",
    )
    dt_est = tuning_service._build_estimator_from_params("Decision Tree", dt_cleaned)
    assert isinstance(dt_est, DecisionTreeClassifier)
    assert dt_est.criterion == "entropy"

    rf_cleaned = tuning_service._clean_best_params(
        {
            "n_estimators": 100,
            "max_depth": 8,
            "min_samples_split": 3,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
            "rf_criterion": "gini",
        },
        "Random Forest",
    )
    rf_est = tuning_service._build_estimator_from_params("Random Forest", rf_cleaned)
    assert isinstance(rf_est, RandomForestClassifier)
    assert rf_est.n_jobs == 1

    dtr_cleaned = tuning_service._clean_best_params(
        {"max_depth": 7, "dtr_criterion": "friedman_mse"},
        "Decision Tree Regressor",
    )
    assert dtr_cleaned["criterion"] == "squared_error"
    dtr_est = tuning_service._build_estimator_from_params("Decision Tree Regressor", dtr_cleaned)
    assert isinstance(dtr_est, DecisionTreeRegressor)
    assert dtr_est.criterion == "squared_error"

    rfr_cleaned = tuning_service._clean_best_params(
        {
            "n_estimators": 150,
            "max_depth": 10,
            "max_features": 0.5,
            # Legacy persisted values must be normalized before reconstruction.
            "rfr_criterion": "friedman_mse",
        },
        "Random Forest Regressor",
    )
    assert rfr_cleaned["criterion"] == "squared_error"
    rfr_est = tuning_service._build_estimator_from_params("Random Forest Regressor", rfr_cleaned)
    assert isinstance(rfr_est, RandomForestRegressor)
    assert rfr_est.criterion == "squared_error"
    assert rfr_est.n_jobs == 1
    assert rfr_est.max_features == 0.5

    lin_est = tuning_service._build_estimator_from_params("Linear Regression", {})
    assert isinstance(lin_est, LinearRegression)


@pytest.mark.parametrize(
    "algorithm",
    ["Logistic Regression", "Decision Tree", "Random Forest"],
)
def test_classification_tuning_all_algorithms(
    algorithm: str,
    classification_df: pd.DataFrame,
    isolated_upload_dir: Path,
) -> None:
    """Verify classification tuning, trial counts, metrics, and artifact output."""
    X_train, X_test, y_train, y_test = tuning_service._reconstruct_split(
        classification_df, "approved", "Classification", {"stratified": True}
    )

    progress_events: List[Dict[str, Any]] = []
    res = tuning_service._execute_optuna_study(
        algorithm=algorithm,
        task_type="Classification",
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        n_trials=4,
        baseline_metrics={"F1 Score": 0.10, "Accuracy": 0.10},
        existing_cv_results={"cv_score": 0.5, "cv_method": "5-Fold Stratified CV", "n_splits": 5},
        dataset_uuid="ds-cls",
        model_uuid="model-cls",
        progress_callback=progress_events.append,
    )

    assert res["total_trials"] == 4
    assert len(res["all_trials"]) == 4
    assert len(progress_events) == 4
    assert progress_events[-1]["tuning_completed_trials"] == 4
    assert progress_events[-1]["tuning_progress_pct"] == 100.0
    assert res["opt_metric"] == "F1 Score"
    assert res["improved"] is True
    assert res["tuned_model_path"] is not None
    assert Path(res["tuned_model_path"]).exists()


@pytest.mark.parametrize(
    "algorithm,expected_trials",
    [
        ("Random Forest Regressor", 4),
        ("Decision Tree Regressor", 4),
        ("Linear Regression", 1),
    ],
)
def test_regression_tuning_all_algorithms(
    algorithm: str,
    expected_trials: int,
    regression_df: pd.DataFrame,
    isolated_upload_dir: Path,
) -> None:
    """Verify regression tuning for RF Regressor, DT Regressor, and Linear Regression."""
    X_train, X_test, y_train, y_test = tuning_service._reconstruct_split(
        regression_df, "price", "Regression", {"stratified": False}
    )

    res = tuning_service._execute_optuna_study(
        algorithm=algorithm,
        task_type="Regression",
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        n_trials=4,
        baseline_metrics={"RMSE": 999999.0},
        existing_cv_results={"cv_score": 50000.0, "cv_method": "5-Fold K-Fold CV", "n_splits": 5},
        dataset_uuid="ds-reg",
        model_uuid="model-reg",
    )

    assert res["total_trials"] == expected_trials
    assert len(res["all_trials"]) == expected_trials
    assert res["opt_metric"] == "RMSE"
    assert res["best_cv_score"] <= 0.0
    assert res["improved"] is True
    assert res["tuned_model_path"] is not None
    assert Path(res["tuned_model_path"]).exists()


def test_leakage_prevention_and_final_refit_on_train_only(
    regression_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    isolated_upload_dir: Path,
) -> None:
    """
    Verify X_test is never used during Optuna CV and final pipeline fits on X_train only.
    """
    X_train, X_test, y_train, y_test = tuning_service._reconstruct_split(
        regression_df, "price", "Regression", {"stratified": False}
    )

    # Corrupt X_test/y_test with extreme values; CV best_cv_score & best_params must be identical
    X_test_corrupted = X_test.copy() * 1000.0 + 99999.0
    y_test_corrupted = y_test.copy() * -500.0

    fit_lengths: List[int] = []
    from sklearn.pipeline import Pipeline

    orig_fit = Pipeline.fit

    def _spy_fit(self: Pipeline, X: Any, y: Any = None, **kw: Any) -> Any:
        fit_lengths.append(len(X))
        assert len(X) <= len(X_train)
        assert not set(X.index).intersection(set(X_test.index))
        return orig_fit(self, X, y, **kw)

    monkeypatch.setattr(Pipeline, "fit", _spy_fit)

    res_clean = tuning_service._execute_optuna_study(
        algorithm="Decision Tree Regressor",
        task_type="Regression",
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        n_trials=3,
        baseline_metrics={"RMSE": 1e9},
        existing_cv_results={},
        dataset_uuid="ds-leak",
        model_uuid="m-leak-1",
    )

    res_corrupted = tuning_service._execute_optuna_study(
        algorithm="Decision Tree Regressor",
        task_type="Regression",
        X_train=X_train,
        y_train=y_train,
        X_test=X_test_corrupted,
        y_test=y_test_corrupted,
        n_trials=3,
        baseline_metrics={"RMSE": 1e9},
        existing_cv_results={},
        dataset_uuid="ds-leak",
        model_uuid="m-leak-2",
    )

    assert res_clean["best_cv_score"] == res_corrupted["best_cv_score"]
    assert res_clean["best_params"] == res_corrupted["best_params"]
    assert fit_lengths[-1] == len(X_train)


def test_pruned_and_failed_trial_handling(
    classification_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    isolated_upload_dir: Path,
) -> None:
    """Verify COMPLETE, PRUNED, and FAIL trial states are accurately tracked."""
    X_train, X_test, y_train, y_test = tuning_service._reconstruct_split(
        classification_df, "approved", "Classification", {"stratified": True}
    )

    call_count = 0

    def _mock_objective_factory(**kwargs: Any) -> Any:
        def _obj(trial: optuna.Trial) -> float:
            nonlocal call_count
            call_count += 1
            trial.suggest_int("max_depth", 2, 10)
            if call_count == 2:
                raise optuna.TrialPruned()
            if call_count == 3:
                raise RuntimeError("Simulated trial failure")
            return 0.8 + 0.01 * call_count

        return _obj

    monkeypatch.setattr(tuning_service, "_build_objective", _mock_objective_factory)

    res = tuning_service._execute_optuna_study(
        algorithm="Decision Tree",
        task_type="Classification",
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        n_trials=4,
        baseline_metrics={"F1 Score": 1.0},
        existing_cv_results={},
        dataset_uuid="ds-states",
        model_uuid="m-states",
    )

    states = [t["state"] for t in res["all_trials"]]
    assert states == ["COMPLETE", "PRUNED", "FAIL", "COMPLETE"]
    assert res["trial_counts"] == {"complete": 2, "pruned": 1, "fail": 1}
    assert res["improved"] is False
    assert res["tuned_model_path"] is None


def test_all_trials_failed_raises_value_error(
    classification_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify study raises ValueError when every trial fails."""
    X_train, X_test, y_train, y_test = tuning_service._reconstruct_split(
        classification_df, "approved", "Classification", {"stratified": True}
    )

    def _failing_obj(**kwargs: Any) -> Any:
        def _obj(trial: optuna.Trial) -> float:
            raise RuntimeError("Boom")

        return _obj

    monkeypatch.setattr(tuning_service, "_build_objective", _failing_obj)

    with pytest.raises(ValueError, match="All Optuna trials failed"):
        tuning_service._execute_optuna_study(
            algorithm="Decision Tree",
            task_type="Classification",
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            n_trials=2,
            baseline_metrics={"F1 Score": 0.5},
            existing_cv_results={},
            dataset_uuid="ds-fail",
            model_uuid="m-fail",
        )


def test_baseline_artifact_retained_when_not_improved(
    classification_df: pd.DataFrame,
    isolated_upload_dir: Path,
) -> None:
    """Verify tuned artifact is not created/replaced when tuned score does not beat baseline."""
    X_train, X_test, y_train, y_test = tuning_service._reconstruct_split(
        classification_df, "approved", "Classification", {"stratified": True}
    )

    res = tuning_service._execute_optuna_study(
        algorithm="Decision Tree",
        task_type="Classification",
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        n_trials=3,
        baseline_metrics={"F1 Score": 1.0},
        existing_cv_results={},
        dataset_uuid="ds-retain",
        model_uuid="m-retain",
    )

    assert res["improved"] is False
    assert res["tuned_model_path"] is None


class _FakeExecuteResult:
    def __init__(self, obj: Any) -> None:
        self._obj = obj

    def scalar_one_or_none(self) -> Any:
        return self._obj


class _FakeSession:
    def __init__(
        self,
        model: TrainedModel,
        prep: DatasetPreprocessing,
        fail_on_commit_number: int | None = None,
    ) -> None:
        self.model = model
        self.prep = prep
        self.fail_on_commit_number = fail_on_commit_number
        self.commit_calls = 0
        self._committed_state = {
            "metrics": dict(model.metrics or {}),
            "hyperparameters": dict(model.hyperparameters or {}),
            "model_path": model.model_path,
            "metadata_info": dict(model.metadata_info or {}),
            "training_duration": model.training_duration,
        }

    async def execute(self, stmt: Any) -> _FakeExecuteResult:
        stmt_text = str(stmt)
        if "dataset_preprocessing" in stmt_text:
            return _FakeExecuteResult(self.prep)
        return _FakeExecuteResult(self.model)

    async def commit(self) -> None:
        self.commit_calls += 1
        if (
            self.fail_on_commit_number is not None
            and self.commit_calls == self.fail_on_commit_number
        ):
            raise RuntimeError("Simulated DB commit failure")
        self._committed_state = {
            "metrics": dict(self.model.metrics or {}),
            "hyperparameters": dict(self.model.hyperparameters or {}),
            "model_path": self.model.model_path,
            "metadata_info": dict(self.model.metadata_info or {}),
            "training_duration": self.model.training_duration,
        }

    async def rollback(self) -> None:
        self.model.metrics = dict(self._committed_state["metrics"])
        self.model.hyperparameters = dict(self._committed_state["hyperparameters"])
        self.model.model_path = self._committed_state["model_path"]
        self.model.metadata_info = dict(self._committed_state["metadata_info"])
        self.model.training_duration = self._committed_state["training_duration"]


async def test_run_tuning_lifecycle_and_event_loop_responsiveness(
    classification_df: pd.DataFrame,
    isolated_upload_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify run_tuning transitions QUEUED -> RUNNING -> COMPLETED, persists trial progress,
    and keeps the asyncio event loop responsive during CPU-bound optimization.
    """
    clean_csv = isolated_upload_dir / "clean.csv"
    classification_df.to_csv(clean_csv, index=False)

    baseline_path = isolated_upload_dir / "baseline.joblib"
    joblib.dump({"baseline": True}, baseline_path)

    model_uuid = str(uuid.uuid4())
    model_rec = TrainedModel(
        id=1,
        uuid=model_uuid,
        dataset_id=10,
        name="Decision Tree (Auto)",
        algorithm="Decision Tree",
        task_type="Classification",
        target_column="approved",
        status="COMPLETED",
        metrics={"F1 Score": 0.1, "Accuracy": 0.1},
        hyperparameters={"max_depth": 2},
        metadata_info={"stratified": True, "tuning_status": "QUEUED"},
        training_duration=0.5,
        model_path=str(baseline_path),
    )
    prep_rec = DatasetPreprocessing(
        id=1,
        dataset_id=10,
        clean_dataset_path=str(clean_csv),
        status="COMPLETED",
    )

    shared_session = _FakeSession(model_rec, prep_rec)

    @asynccontextmanager
    async def _fake_session_ctx() -> Any:
        yield shared_session

    monkeypatch.setattr(app_database, "AsyncSessionLocal", _fake_session_ctx)

    heartbeat_ticks = 0

    async def _heartbeat() -> None:
        nonlocal heartbeat_ticks
        for _ in range(5):
            await asyncio.sleep(0.01)
            heartbeat_ticks += 1

    await asyncio.gather(
        tuning_service.run_tuning(
            dataset_uuid="ds-live",
            model_uuid=model_uuid,
            user_id=1,
            n_trials=4,
        ),
        _heartbeat(),
    )

    assert heartbeat_ticks == 5
    meta = model_rec.metadata_info
    assert meta["tuning_status"] == "COMPLETED"
    assert meta["tuning_completed_trials"] == 4
    assert meta["tuning_total_trials"] == 4
    assert meta["tuning_progress_pct"] == 100.0
    assert meta["tuning_improved"] is True
    assert meta["tuning_duration"] is not None
    assert len(meta["tuning_all_trials"]) == 4
    assert Path(model_rec.model_path).exists()
    assert model_rec.model_path != str(baseline_path)


async def test_run_tuning_optimization_failure_transitions_to_failed(
    classification_df: pd.DataFrame,
    isolated_upload_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exceptions during optimization must transition tuning_status to FAILED and keep baseline."""
    clean_csv = isolated_upload_dir / "clean.csv"
    classification_df.to_csv(clean_csv, index=False)

    baseline_path = isolated_upload_dir / "baseline.joblib"
    joblib.dump({"baseline": True}, baseline_path)

    model_uuid = str(uuid.uuid4())
    model_rec = TrainedModel(
        id=1,
        uuid=model_uuid,
        dataset_id=10,
        name="Random Forest (Auto)",
        algorithm="Random Forest",
        task_type="Classification",
        target_column="approved",
        status="COMPLETED",
        metrics={"F1 Score": 0.90},
        hyperparameters={"n_estimators": 100},
        metadata_info={"stratified": True, "tuning_status": "QUEUED"},
        training_duration=1.0,
        model_path=str(baseline_path),
    )
    prep_rec = DatasetPreprocessing(
        id=1,
        dataset_id=10,
        clean_dataset_path=str(clean_csv),
        status="COMPLETED",
    )

    shared_session = _FakeSession(model_rec, prep_rec)

    @asynccontextmanager
    async def _fake_session_ctx() -> Any:
        yield shared_session

    monkeypatch.setattr(app_database, "AsyncSessionLocal", _fake_session_ctx)

    def _boom(**kwargs: Any) -> Dict[str, Any]:
        raise RuntimeError("Unexpected solver crash")

    monkeypatch.setattr(tuning_service, "_execute_optuna_study", _boom)

    await tuning_service.run_tuning(
        dataset_uuid="ds-err",
        model_uuid=model_uuid,
        user_id=1,
        n_trials=3,
    )

    assert model_rec.metadata_info["tuning_status"] == "FAILED"
    assert "Unexpected solver crash" in model_rec.metadata_info["tuning_error"]
    assert model_rec.model_path == str(baseline_path)
    assert model_rec.metrics == {"F1 Score": 0.90}
    assert model_rec.hyperparameters == {"n_estimators": 100}


async def test_run_tuning_final_persistence_failure_does_not_leave_running(
    classification_df: pd.DataFrame,
    isolated_upload_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    If Step 3 DB commit fails, tuning_status must transition to FAILED (not stay RUNNING),
    uncommitted tuned artifact must be removed, and baseline artifact must stay intact.
    """
    clean_csv = isolated_upload_dir / "clean.csv"
    classification_df.to_csv(clean_csv, index=False)

    baseline_path = isolated_upload_dir / "baseline.joblib"
    joblib.dump({"baseline": True}, baseline_path)

    model_uuid = str(uuid.uuid4())
    model_rec = TrainedModel(
        id=1,
        uuid=model_uuid,
        dataset_id=10,
        name="Decision Tree (Auto)",
        algorithm="Decision Tree",
        task_type="Classification",
        target_column="approved",
        status="COMPLETED",
        metrics={"F1 Score": 0.1},
        hyperparameters={"max_depth": 2},
        metadata_info={"stratified": True, "tuning_status": "QUEUED"},
        training_duration=1.0,
        model_path=str(baseline_path),
    )
    prep_rec = DatasetPreprocessing(
        id=1,
        dataset_id=10,
        clean_dataset_path=str(clean_csv),
        status="COMPLETED",
    )

    uncommitted_tuned = isolated_upload_dir / "tuned_uncommitted.joblib"
    joblib.dump({"tuned": True}, uncommitted_tuned)

    def _fake_study(**kwargs: Any) -> Dict[str, Any]:
        return {
            "improved": True,
            "tuned_metrics": {"F1 Score": 0.99},
            "best_params": {"max_depth": 8},
            "best_trial_number": 1,
            "best_cv_score": 0.98,
            "opt_metric": "F1 Score",
            "baseline_score": 0.1,
            "tuned_score": 0.99,
            "tune_duration": 0.42,
            "final_fit_duration": 0.05,
            "tuned_model_path": str(uncommitted_tuned),
            "all_trials": [{"trial_number": 1, "score": 0.98, "params": {}, "state": "COMPLETE"}],
            "tuned_eval_details": {},
            "total_trials": 1,
            "effective_n_trials": 1,
            "trial_counts": {"complete": 1, "pruned": 0, "fail": 0},
        }

    monkeypatch.setattr(tuning_service, "_execute_optuna_study", _fake_study)

    # Commit #1 marks RUNNING; Commit #2 is Step 3 persistence (fails); Commit #3 marks FAILED
    shared_session = _FakeSession(model_rec, prep_rec, fail_on_commit_number=2)

    @asynccontextmanager
    async def _fake_session_ctx() -> Any:
        yield shared_session

    monkeypatch.setattr(app_database, "AsyncSessionLocal", _fake_session_ctx)

    await tuning_service.run_tuning(
        dataset_uuid="ds-persist-err",
        model_uuid=model_uuid,
        user_id=1,
        n_trials=1,
    )

    assert model_rec.metadata_info["tuning_status"] == "FAILED"
    assert "Result persistence failed" in model_rec.metadata_info["tuning_error"]
    assert model_rec.metadata_info["tuning_duration"] == 0.42
    assert model_rec.model_path == str(baseline_path)
    assert not uncommitted_tuned.exists()


async def test_startup_recovery_marks_interrupted_jobs_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify server lifespan startup recovery marks active training and tuning jobs FAILED."""
    from app.main import app, lifespan

    interrupted_tuning_rec = TrainedModel(
        id=2,
        uuid=str(uuid.uuid4()),
        dataset_id=1,
        name="Random Forest (Auto)",
        algorithm="Random Forest",
        task_type="Classification",
        target_column="approved",
        status="COMPLETED",
        metadata_info={"tuning_status": "RUNNING"},
    )

    class _RecoveryResult:
        def __init__(self, rowcount: int = 0, items: List[Any] | None = None) -> None:
            self.rowcount = rowcount
            self._items = items or []

        def scalars(self) -> Any:
            mock_scalars = MagicMock()
            mock_scalars.all.return_value = self._items
            return mock_scalars

    class _RecoverySession:
        def __init__(self) -> None:
            self.committed = False

        async def execute(self, stmt: Any) -> _RecoveryResult:
            if str(stmt).lstrip().upper().startswith("UPDATE"):
                return _RecoveryResult(rowcount=1)
            return _RecoveryResult(items=[interrupted_tuning_rec])

        async def commit(self) -> None:
            self.committed = True

    recovery_session = _RecoverySession()

    @asynccontextmanager
    async def _fake_session_ctx() -> Any:
        yield recovery_session

    monkeypatch.setattr(app_database, "AsyncSessionLocal", _fake_session_ctx)

    async with lifespan(app):
        pass

    assert recovery_session.committed is True
    assert interrupted_tuning_rec.metadata_info["tuning_status"] == "FAILED"
    assert "interrupted by server restart" in interrupted_tuning_rec.metadata_info["tuning_error"]
