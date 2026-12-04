"""Shared pytest fixtures for unit and integration tests."""

import os
import shutil
import uuid
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Coroutine, Dict, List

import pandas as pd
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

# Ensure settings can initialize in isolated unit test environments without .env
_BACKEND_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
if not _BACKEND_ENV_FILE.exists() and "DATABASE_URL" not in os.environ:
    os.environ["DATABASE_URL"] = os.environ.get(
        "TEST_DATABASE_URL",
        "postgresql+asyncpg://postgres:password@localhost:5432/autods",
    )
os.environ.setdefault("SECRET_KEY", "test-secret-key-for-automated-tests")

import app.database as app_database  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.core.security import create_access_token, hash_password  # noqa: E402
from app.database import get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.models.dataset import Dataset  # noqa: E402
from app.models.dataset_preprocessing import DatasetPreprocessing  # noqa: E402
from app.models.dataset_profile import DatasetProfile  # noqa: E402
from app.models.trained_model import TrainedModel  # noqa: E402
from app.models.user import User  # noqa: E402
from app.services import (  # noqa: E402
    dataset_service,
    model_training_service,
    preprocessing_service,
    tuning_service,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    """Return path to CSV test fixtures directory."""
    return FIXTURES_DIR


@pytest.fixture
def classification_df() -> pd.DataFrame:
    """Load the classification CSV fixture."""
    return pd.read_csv(FIXTURES_DIR / "classification.csv")


@pytest.fixture
def regression_df() -> pd.DataFrame:
    """Load the regression CSV fixture."""
    return pd.read_csv(FIXTURES_DIR / "regression.csv")


@pytest.fixture
def categorical_df() -> pd.DataFrame:
    """Load the categorical CSV fixture."""
    return pd.read_csv(FIXTURES_DIR / "categorical.csv")


@pytest.fixture
def time_series_df() -> pd.DataFrame:
    """Load the time-series CSV fixture."""
    return pd.read_csv(FIXTURES_DIR / "time_series.csv")


@pytest.fixture
def isolated_upload_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate UPLOAD_DIR to a temporary directory per test."""
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    settings = get_settings()
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(upload_dir))
    monkeypatch.setattr(dataset_service.settings, "UPLOAD_DIR", str(upload_dir))
    monkeypatch.setattr(preprocessing_service.settings, "UPLOAD_DIR", str(upload_dir))
    monkeypatch.setattr(model_training_service.settings, "UPLOAD_DIR", str(upload_dir))
    monkeypatch.setattr(tuning_service.settings, "UPLOAD_DIR", str(upload_dir))
    return upload_dir


@pytest.fixture
async def db_env(
    isolated_upload_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncGenerator[Dict[str, Any], None]:
    """
    Create an isolated per-test NullPool async engine and session factory.
    Overrides get_db and app.database.AsyncSessionLocal so background tasks
    share the active event loop safely and test records are deleted on teardown.
    """
    db_url = os.environ.get("TEST_DATABASE_URL") or get_settings().DATABASE_URL
    test_engine = create_async_engine(db_url, poolclass=NullPool, echo=False)
    session_factory = async_sessionmaker(
        bind=test_engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
        class_=AsyncSession,
    )

    monkeypatch.setattr(app_database, "engine", test_engine)
    monkeypatch.setattr(app_database, "AsyncSessionLocal", session_factory)

    async def _override_get_db() -> AsyncGenerator[AsyncSession, None]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = _override_get_db
    created_user_ids: List[int] = []

    try:
        yield {
            "session_factory": session_factory,
            "created_user_ids": created_user_ids,
            "upload_dir": isolated_upload_dir,
        }
    finally:
        app.dependency_overrides.pop(get_db, None)
        if created_user_ids:
            async with session_factory() as cleanup_db:
                await cleanup_db.execute(delete(User).where(User.id.in_(created_user_ids)))
                await cleanup_db.commit()
        await test_engine.dispose()


@pytest.fixture
async def db_session(db_env: Dict[str, Any]) -> AsyncGenerator[AsyncSession, None]:
    """Provide an async SQLAlchemy session for integration tests."""
    session_factory = db_env["session_factory"]
    async with session_factory() as session:
        yield session


@pytest.fixture
async def async_client(db_env: Dict[str, Any]) -> AsyncGenerator[AsyncClient, None]:
    """Provide an httpx AsyncClient wired to the FastAPI app."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client


@pytest.fixture
async def user_factory(
    db_env: Dict[str, Any],
) -> Callable[[str], Coroutine[Any, Any, User]]:
    """Factory fixture that creates isolated test users and registers them for cleanup."""
    session_factory = db_env["session_factory"]
    created_user_ids: List[int] = db_env["created_user_ids"]

    async def _create_user(prefix: str = "tester") -> User:
        unique_suffix = uuid.uuid4().hex[:10]
        async with session_factory() as db:
            user = User(
                name=f"Test {prefix}",
                email=f"{prefix}_{unique_suffix}@autods-test.local",
                hashed_password=hash_password("TestPassword123!"),
                is_active=True,
                is_superuser=False,
            )
            db.add(user)
            await db.commit()
            await db.refresh(user)
            created_user_ids.append(int(user.id))
            return user

    return _create_user


@pytest.fixture
async def test_user(user_factory: Callable[[str], Coroutine[Any, Any, User]]) -> User:
    """Create a primary authenticated test user."""
    return await user_factory("primary")


@pytest.fixture
async def other_user(user_factory: Callable[[str], Coroutine[Any, Any, User]]) -> User:
    """Create a secondary user for cross-user ownership tests."""
    return await user_factory("other")


@pytest.fixture
def auth_headers(test_user: User) -> Dict[str, str]:
    """Bearer Authorization headers for test_user."""
    token = create_access_token(subject=str(test_user.uuid))
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def other_auth_headers(other_user: User) -> Dict[str, str]:
    """Bearer Authorization headers for other_user."""
    token = create_access_token(subject=str(other_user.uuid))
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
async def dataset_bundle_factory(
    db_env: Dict[str, Any],
) -> Callable[..., Coroutine[Any, Any, Dict[str, Any]]]:
    """
    Create a Dataset, DatasetProfile, DatasetPreprocessing, and optionally train
    baseline models using real files inside the isolated upload directory.
    """
    session_factory = db_env["session_factory"]
    upload_dir: Path = db_env["upload_dir"]

    async def _create_bundle(
        owner: User,
        fixture_filename: str,
        task_type: str,
        target_column: str,
        train: bool = True,
        datetime_column: str | None = None,
    ) -> Dict[str, Any]:
        src_path = FIXTURES_DIR / fixture_filename
        ds_uuid = uuid.uuid4()
        stored_name = f"{ds_uuid}.csv"
        raw_dest = upload_dir / stored_name
        clean_dest = upload_dir / f"{ds_uuid}_clean_v1.csv"
        shutil.copy2(src_path, raw_dest)
        shutil.copy2(src_path, clean_dest)

        df = pd.read_csv(clean_dest)
        column_types: Dict[str, List[str]] = {
            "numeric": [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])],
            "categorical": [c for c in df.columns if df[c].dtype == object],
            "boolean": [],
            "datetime": [datetime_column] if datetime_column else [],
        }

        async with session_factory() as db:
            dataset = Dataset(
                uuid=ds_uuid,
                user_id=owner.id,
                original_filename=fixture_filename,
                stored_filename=stored_name,
                file_path=str(raw_dest),
                file_size=raw_dest.stat().st_size,
                mime_type="text/csv",
                extension=".csv",
                status="completed",
            )
            db.add(dataset)
            await db.flush()

            profile = DatasetProfile(
                dataset_id=dataset.id,
                quality_score=95.0,
                quality_level="Excellent",
                recommended_task=task_type,
                recommended_target=target_column,
                row_count=len(df),
                column_count=len(df.columns),
                profile_data={
                    "general": {
                        "row_count": len(df),
                        "column_count": len(df.columns),
                        "column_types": column_types,
                    }
                },
            )
            db.add(profile)

            preprocessing = DatasetPreprocessing(
                dataset_id=dataset.id,
                recommendations=[],
                actions_applied=[],
                processing_summary={"messages": ["Ready"]},
                clean_dataset_path=str(clean_dest),
                status="COMPLETED",
            )
            db.add(preprocessing)
            await db.commit()
            await db.refresh(dataset)

        models: List[TrainedModel] = []
        if train:
            async with session_factory() as db:
                _, bg_params = await model_training_service.train_models(
                    dataset_uuid=dataset.uuid,
                    user_id=owner.id,
                    db=db,
                )
            await model_training_service.run_model_training(**bg_params)
            async with session_factory() as db:
                models = await model_training_service.get_trained_models(
                    dataset_uuid=dataset.uuid,
                    user_id=owner.id,
                    db=db,
                )

        return {
            "dataset": dataset,
            "models": models,
            "clean_path": clean_dest,
        }

    return _create_bundle


@pytest.fixture
async def trained_classification_bundle(
    test_user: User,
    dataset_bundle_factory: Callable[..., Coroutine[Any, Any, Dict[str, Any]]],
) -> Dict[str, Any]:
    """Fixture providing a trained classification dataset and its baseline models."""
    return await dataset_bundle_factory(
        owner=test_user,
        fixture_filename="classification.csv",
        task_type="Classification",
        target_column="approved",
        train=True,
    )


@pytest.fixture
async def trained_regression_bundle(
    test_user: User,
    dataset_bundle_factory: Callable[..., Coroutine[Any, Any, Dict[str, Any]]],
) -> Dict[str, Any]:
    """Fixture providing a trained regression dataset and its baseline models."""
    return await dataset_bundle_factory(
        owner=test_user,
        fixture_filename="regression.csv",
        task_type="Regression",
        target_column="price",
        train=True,
    )
