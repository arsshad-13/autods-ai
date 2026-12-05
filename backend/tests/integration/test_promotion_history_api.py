"""Integration tests for PostgreSQL-backed MLflow promotion audit history."""

import asyncio
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, select

from app.config import get_settings
from app.main import app
from app.models.dataset import Dataset
from app.models.model_promotion_event import ModelPromotionEvent
from app.models.trained_model import TrainedModel
from app.models.user import User
from app.services import mlflow_service, promotion_history_service


@pytest.fixture
def isolated_mlflow_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Dict[str, Any]:
    """Configure an isolated SQLite + local artifact store for MLflow registry tests."""
    db_path = (tmp_path / "mlflow_promo_int.db").resolve()
    artifact_dir = (tmp_path / "mlflow_promo_artifacts").resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{db_path.as_posix()}"

    settings = get_settings()
    monkeypatch.setattr(settings, "MLFLOW_ENABLED", True)
    monkeypatch.setattr(settings, "MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(settings, "MLFLOW_ARTIFACT_ROOT", str(artifact_dir))
    monkeypatch.setattr(settings, "MLFLOW_EXPERIMENT_PREFIX", "autods_promo")
    return {"uri": uri, "artifact_dir": artifact_dir}


async def test_promotion_history_assignment_removal_ordering_and_ownership_isolation(
    async_client: AsyncClient,
    test_user: User,
    other_user: User,
    auth_headers: Dict[str, str],
    other_auth_headers: Dict[str, str],
    dataset_bundle_factory: Callable[..., Coroutine[Any, Any, Dict[str, Any]]],
    db_env: Dict[str, Any],
    isolated_mlflow_store: Dict[str, Any],
) -> None:
    """
    Verify:
      - Assignment and removal create distinct PostgreSQL audit rows
      - Multiple events remain in newest-first chronological order (acted_at DESC, id DESC)
      - Ownership isolation blocks other users on HTTP and DB service layers
      - RegisteredModelDetail & AliasActionResponse API contracts are preserved
    """
    bundle = await dataset_bundle_factory(
        owner=test_user,
        fixture_filename="classification.csv",
        task_type="Classification",
        target_column="approved",
        train=True,
    )
    models = bundle["models"]
    rf_model = next((m for m in models if m.algorithm == "Random Forest"), models[0])
    reg_name = (rf_model.metadata_info or {})["mlflow_registered_model_name"]

    # Register a 2nd version so we can test v1 -> v2 champion replacement
    reg_resp = await async_client.post(
        "/api/v1/registry/models/register",
        json={"model_uuid": str(rf_model.uuid)},
        headers=auth_headers,
    )
    assert reg_resp.status_code == 201
    versions = [v["version"] for v in reg_resp.json()["versions"]]
    assert "1" in versions and "2" in versions

    # Step 1: Promote v1 -> champion
    r1 = await async_client.post(
        f"/api/v1/registry/models/{reg_name}/versions/1/aliases/champion",
        headers=auth_headers,
    )
    assert r1.status_code == 200
    r1_json = r1.json()
    assert r1_json["action"] == "assigned"
    assert r1_json["alias"] == "champion"
    assert r1_json["version"] == "1"
    assert r1_json["previous_champion_version"] is None
    assert r1_json["aliases"]["champion"] == "1"

    # Step 2: Assign v1 -> candidate
    r2 = await async_client.post(
        f"/api/v1/registry/models/{reg_name}/versions/1/aliases/candidate",
        headers=auth_headers,
    )
    assert r2.status_code == 200

    # Step 3: Promote v2 -> champion (replaces v1)
    r3 = await async_client.post(
        f"/api/v1/registry/models/{reg_name}/versions/2/aliases/champion",
        headers=auth_headers,
    )
    assert r3.status_code == 200
    assert r3.json()["previous_champion_version"] == "1"

    # Step 4: Remove champion alias from v2
    r4 = await async_client.delete(
        f"/api/v1/registry/models/{reg_name}/versions/2/aliases/champion",
        headers=auth_headers,
    )
    assert r4.status_code == 200
    assert r4.json()["action"] == "removed"
    assert r4.json()["previous_champion_version"] == "2"

    # Step 5: Verify GET /registry/models/{model_name} returns full newest-first PG history
    detail_resp = await async_client.get(
        f"/api/v1/registry/models/{reg_name}",
        headers=auth_headers,
    )
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    history = detail["promotion_history"]
    assert len(history) == 4

    observed_tuples = [
        (e["action"], e["alias"], e["version"], e["previous_champion_version"])
        for e in history
    ]
    assert observed_tuples == [
        ("removed", "champion", "2", "2"),
        ("assigned", "champion", "2", "1"),
        ("assigned", "candidate", "1", None),
        ("assigned", "champion", "1", None),
    ]
    for evt in history:
        assert evt["acted_by_user_uuid"] == str(test_user.uuid)
        parsed_ts = datetime.fromisoformat(evt["acted_at"])
        assert parsed_ts.tzinfo is not None

    # Ownership isolation checks
    assert (
        await async_client.get(f"/api/v1/registry/models/{reg_name}", headers=other_auth_headers)
    ).status_code == 404
    assert (
        await async_client.post(
            f"/api/v1/registry/models/{reg_name}/versions/2/aliases/champion",
            headers=other_auth_headers,
        )
    ).status_code == 404
    assert (
        await async_client.delete(
            f"/api/v1/registry/models/{reg_name}/versions/1/aliases/candidate",
            headers=other_auth_headers,
        )
    ).status_code == 404

    session_factory = db_env["session_factory"]
    async with session_factory() as db:
        other_rows = await promotion_history_service.get_promotion_history(
            db=db,
            user_id=int(other_user.id),
            registered_model_name=reg_name,
        )
        assert other_rows == []

        # Deleting TrainedModel preserves ModelPromotionEvent rows via ON DELETE SET NULL
        await db.execute(delete(TrainedModel).where(TrainedModel.id == rf_model.id))
        await db.commit()

        db_rows = (
            await db.execute(
                select(ModelPromotionEvent)
                .where(
                    ModelPromotionEvent.user_id == test_user.id,
                    ModelPromotionEvent.registered_model_name == reg_name,
                )
                .order_by(ModelPromotionEvent.acted_at.desc(), ModelPromotionEvent.id.desc())
            )
        ).scalars().all()
        assert len(db_rows) == 4
        assert all(r.trained_model_id is None for r in db_rows)
        assert all(r.model_uuid == rf_model.uuid for r in db_rows)


async def test_concurrent_promotion_inserts_do_not_lose_events(
    test_user: User,
    db_env: Dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify concurrent PostgreSQL promotion audit inserts and concurrent FastAPI
    alias requests retain every single event without lost updates.
    """
    session_factory = db_env["session_factory"]
    fixed_ts = datetime(2026, 12, 5, 11, 0, 0, tzinfo=timezone.utc)
    reg_name = f"autods_concurrent_{uuid.uuid4().hex[:8]}"
    model_uuid_str = str(uuid.uuid4())

    # 1. Direct concurrent PostgreSQL inserts across independent AsyncSessions
    async def _insert_one(idx: int) -> None:
        async with session_factory() as session:
            await promotion_history_service.record_promotion_event(
                db=session,
                user_id=int(test_user.id),
                acted_by_user_uuid=str(test_user.uuid),
                registered_model_name=reg_name,
                alias="champion" if idx % 2 == 0 else "candidate",
                version=str(idx + 1),
                action="assigned",
                previous_champion_version=str(idx) if idx % 2 == 0 and idx > 0 else None,
                model_uuid_str=model_uuid_str,
                acted_at=fixed_ts,
            )

    await asyncio.gather(*(_insert_one(i) for i in range(12)))

    async with session_factory() as db:
        history = await promotion_history_service.get_promotion_history(
            db=db,
            user_id=int(test_user.id),
            registered_model_name=reg_name,
        )
        assert len(history) == 12
        assert {e.version for e in history} == {str(i + 1) for i in range(12)}

    # 2. Concurrent FastAPI HTTP requests with mocked thread-safe MLflow client wrapper
    async def _stub_assign_alias(**kwargs: Any):
        from app.schemas.mlflow import AliasActionResponse

        return (
            AliasActionResponse(
                model_name=kwargs["model_name"],
                version=kwargs["version"],
                alias=kwargs["alias"],
                action="assigned",
                previous_champion_version=None,
                aliases={kwargs["alias"]: kwargs["version"]},
                message="ok",
            ),
            model_uuid_str,
        )

    monkeypatch.setattr(mlflow_service, "assign_model_alias", _stub_assign_alias)
    from app.core.security import create_access_token

    token = create_access_token(subject=str(test_user.uuid))
    headers = {"Authorization": f"Bearer {token}"}
    http_reg_name = f"autods_http_concurrent_{uuid.uuid4().hex[:8]}"

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        responses = await asyncio.gather(
            *(
                client.post(
                    f"/api/v1/registry/models/{http_reg_name}/versions/{idx + 1}/aliases/candidate",
                    headers=headers,
                )
                for idx in range(8)
            )
        )
    assert all(r.status_code == 200 for r in responses)

    async with session_factory() as db:
        http_history = await promotion_history_service.get_promotion_history(
            db=db,
            user_id=int(test_user.id),
            registered_model_name=http_reg_name,
        )
        assert len(http_history) == 8
        assert {e.version for e in http_history} == {str(i + 1) for i in range(8)}


async def test_postgres_audit_failure_after_mlflow_alias_returns_500_partial_success(
    async_client: AsyncClient,
    test_user: User,
    auth_headers: Dict[str, str],
    dataset_bundle_factory: Callable[..., Coroutine[Any, Any, Dict[str, Any]]],
    db_env: Dict[str, Any],
    isolated_mlflow_store: Dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    If MLflow alias update succeeds but PostgreSQL insert fails, endpoint must return
    HTTP 500 with an explicit partial-success message and not claim MLflow rollback.
    """
    bundle = await dataset_bundle_factory(
        owner=test_user,
        fixture_filename="classification.csv",
        task_type="Classification",
        target_column="approved",
        train=True,
    )
    models = bundle["models"]
    rf_model = next((m for m in models if m.algorithm == "Random Forest"), models[0])
    reg_name = (rf_model.metadata_info or {})["mlflow_registered_model_name"]

    async def _db_crash(**_kwargs: Any) -> Any:
        raise RuntimeError("simulated database write failure")

    monkeypatch.setattr(promotion_history_service, "record_promotion_event", _db_crash)

    resp = await async_client.post(
        f"/api/v1/registry/models/{reg_name}/versions/1/aliases/champion",
        headers=auth_headers,
    )
    assert resp.status_code == 500
    detail = resp.json()["detail"]
    assert "MLflow" in detail
    assert "PostgreSQL failed" in detail
    assert "not rolled back" in detail

    # Confirm MLflow indeed kept the alias (not falsely rolled back) & DB has 0 rows
    detail_resp = await async_client.get(
        f"/api/v1/registry/models/{reg_name}",
        headers=auth_headers,
    )
    assert detail_resp.status_code == 200
    assert detail_resp.json()["champion_version"] == "1"
    assert detail_resp.json()["promotion_history"] == []


async def test_legacy_metadata_info_backfill_preserves_order_and_null_unknown_actor(
    db_env: Dict[str, Any],
    test_user: User,
) -> None:
    """
    Verify migration backfill logic defensively migrates legacy JSONB promotion history
    in chronological order while leaving unknown actors as NULL (no false attribution).
    """
    import importlib.util

    migration_path = (
        Path(__file__).resolve().parents[2]
        / "alembic"
        / "versions"
        / "7eaf0475f2d8_add_model_promotion_events.py"
    )
    spec = importlib.util.spec_from_file_location("promo_migration", migration_path)
    assert spec is not None and spec.loader is not None
    migration_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration_mod)

    session_factory = db_env["session_factory"]
    ds_uuid = uuid.uuid4()
    tm_uuid = uuid.uuid4()
    actor_uuid = uuid.uuid4()
    reg_name = f"autods_legacy_{tm_uuid.hex[:8]}"

    async with session_factory() as db:
        ds = Dataset(
            uuid=ds_uuid,
            user_id=test_user.id,
            original_filename="legacy.csv",
            stored_filename=f"{ds_uuid}.csv",
            file_path=f"/tmp/{ds_uuid}.csv",
            file_size=128,
            mime_type="text/csv",
            extension=".csv",
            status="completed",
        )
        db.add(ds)
        await db.flush()

        # Legacy list has newest at index 0, oldest at index 2 (one missing/invalid actor)
        tm = TrainedModel(
            uuid=tm_uuid,
            dataset_id=ds.id,
            name="Legacy RF",
            algorithm="Random Forest",
            task_type="Classification",
            target_column="approved",
            status="COMPLETED",
            metadata_info={
                "mlflow_registered_model_name": reg_name,
                "mlflow_promotion_history": [
                    {
                        "alias": "champion",
                        "version": "2",
                        "action": "removed",
                        "previous_champion_version": "2",
                        "acted_by_user_uuid": str(actor_uuid),
                        "acted_at": "2026-10-03T12:00:00Z",
                    },
                    {
                        "alias": "champion",
                        "version": "2",
                        "action": "assigned",
                        "previous_champion_version": "1",
                        "acted_by_user_uuid": None,  # Unknown actor
                        "acted_at": "2026-10-02T12:00:00+00:00",
                    },
                    {
                        "alias": "champion",
                        "version": "1",
                        "action": "assigned",
                        "previous_champion_version": None,
                        "acted_by_user_uuid": "bad-uuid-format",
                        "acted_at": "2026-10-01T12:00:00+00:00",
                    },
                ],
            },
        )
        db.add(tm)
        await db.commit()

    # Run the migration's sync backfill against the isolated database cleanly
    import sqlalchemy as sa
    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    sync_url = (
        db_env["session_factory"].kw["bind"].url.render_as_string(hide_password=False)
    ).replace("postgresql+asyncpg://", "postgresql+psycopg2://")
    sync_engine = sa.create_engine(sync_url)
    try:
        with sync_engine.begin() as conn:
            ctx = MigrationContext.configure(conn)
            with Operations.context(ctx):
                # Run twice to prove idempotency
                migration_mod._backfill_from_trained_models()
                migration_mod._backfill_from_trained_models()
    finally:
        sync_engine.dispose()

    async with session_factory() as db:
        history = await promotion_history_service.get_promotion_history(
            db=db,
            user_id=int(test_user.id),
            registered_model_name=reg_name,
        )
        assert len(history) == 3
        assert [(h.action, h.version, h.acted_by_user_uuid) for h in history] == [
            ("removed", "2", str(actor_uuid)),
            ("assigned", "2", None),
            ("assigned", "1", None),
        ]
        # Verify legacy JSONB was NOT destructively deleted
        refreshed_tm = (
            await db.execute(select(TrainedModel).where(TrainedModel.uuid == tm_uuid))
        ).scalar_one()
        assert len(refreshed_tm.metadata_info["mlflow_promotion_history"]) == 3
