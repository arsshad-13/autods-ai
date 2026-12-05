"""add_model_promotion_events

Revision ID: 7eaf0475f2d8
Revises: ec53b697130a
Create Date: 2026-12-05 10:20:27.563228

"""

import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Optional, Sequence, Union

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

logger = logging.getLogger("alembic.runtime.migration")

# revision identifiers, used by Alembic.
revision: str = "7eaf0475f2d8"
down_revision: Union[str, None] = "ec53b697130a"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_ALLOWED_ALIASES = frozenset({"candidate", "champion"})
_ALLOWED_ACTIONS = frozenset({"assigned", "removed"})


def _derive_registered_model_name(task_type: str, algorithm: str, model_uuid: Any) -> str:
    task_slug = re.sub(r"[^a-z0-9]+", "_", str(task_type).strip().lower()).strip("_")
    algo_slug = re.sub(r"[^a-z0-9]+", "_", str(algorithm).strip().lower()).strip("_")
    uuid_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(model_uuid).strip().lower())
    return f"autods_{task_slug}_{algo_slug}_{uuid_slug}"


def _parse_optional_uuid(raw_value: Any) -> Optional[uuid.UUID]:
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    if not text:
        return None
    try:
        return uuid.UUID(text)
    except ValueError:
        return None


def _parse_utc_timestamp(
    raw_value: Any,
    fallback: datetime,
    model_uuid: Any,
) -> datetime:
    if isinstance(raw_value, datetime):
        return raw_value if raw_value.tzinfo else raw_value.replace(tzinfo=timezone.utc)
    if raw_value is not None:
        text = str(raw_value).strip()
        if text:
            normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
            try:
                parsed = datetime.fromisoformat(normalized)
                return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
            except ValueError:
                pass
    logger.warning(
        "Promotion history backfill missing/unparseable acted_at for model %s; "
        "using trained_models fallback timestamp.",
        model_uuid,
    )
    return fallback if fallback.tzinfo else fallback.replace(tzinfo=timezone.utc)


def _backfill_from_trained_models() -> None:
    """
    Defensively backfill legacy ``metadata_info['mlflow_promotion_history']`` entries
    into ``model_promotion_events`` without modifying or deleting source JSONB data.

    Actor policy: When a legacy item's ``acted_by_user_uuid`` is absent or invalid,
    ``acted_by_user_uuid`` is stored as NULL rather than misattributing to the dataset owner.
    """
    conn = op.get_bind()
    source_rows = conn.execute(
        sa.text(
            """
            SELECT
                tm.id AS trained_model_id,
                tm.uuid AS model_uuid,
                tm.algorithm AS algorithm,
                tm.task_type AS task_type,
                tm.metadata_info AS metadata_info,
                tm.created_at AS created_at,
                tm.updated_at AS updated_at,
                d.user_id AS user_id
            FROM trained_models tm
            JOIN datasets d ON tm.dataset_id = d.id
            WHERE tm.metadata_info IS NOT NULL
              AND tm.metadata_info ? 'mlflow_promotion_history'
            """
        )
    ).mappings()

    events_table = sa.table(
        "model_promotion_events",
        sa.column("uuid", postgresql.UUID(as_uuid=True)),
        sa.column("user_id", sa.Integer()),
        sa.column("trained_model_id", sa.Integer()),
        sa.column("model_uuid", postgresql.UUID(as_uuid=True)),
        sa.column("registered_model_name", sa.String(255)),
        sa.column("alias", sa.String(32)),
        sa.column("version", sa.String(32)),
        sa.column("action", sa.String(32)),
        sa.column("previous_champion_version", sa.String(32)),
        sa.column("acted_by_user_uuid", postgresql.UUID(as_uuid=True)),
        sa.column("acted_at", sa.DateTime(timezone=True)),
    )

    for row in source_rows:
        meta = row["metadata_info"]
        if not isinstance(meta, dict):
            raise RuntimeError(
                f"Expected JSON object in trained_models.metadata_info "
                f"for id={row['trained_model_id']}"
            )
        raw_history = meta.get("mlflow_promotion_history")
        if raw_history is None:
            continue
        if isinstance(raw_history, dict):
            raw_history = [raw_history]
        elif not isinstance(raw_history, list):
            raise RuntimeError(
                f"Expected list for metadata_info['mlflow_promotion_history'] "
                f"on trained_model id={row['trained_model_id']}"
            )

        reg_name = str(meta.get("mlflow_registered_model_name") or "").strip()
        if not reg_name:
            reg_name = _derive_registered_model_name(
                row["task_type"], row["algorithm"], row["model_uuid"]
            )

        fallback_ts = row["updated_at"] or row["created_at"] or datetime.now(timezone.utc)
        parsed_model_uuid = _parse_optional_uuid(row["model_uuid"])

        # Preload existing tuple counts so re-running backfill is idempotent while
        # preserving multiple legacy events that share an identical fallback timestamp.
        existing_rows = conn.execute(
            sa.text(
                """
                SELECT alias, version, action, acted_at
                FROM model_promotion_events
                WHERE user_id = :user_id
                  AND registered_model_name = :reg_name
                """
            ),
            {"user_id": int(row["user_id"]), "reg_name": reg_name},
        ).all()
        existing_counts: dict[tuple[str, str, str, datetime], int] = {}
        for er in existing_rows:
            ts = er[3] if er[3].tzinfo else er[3].replace(tzinfo=timezone.utc)
            k = (str(er[0]), str(er[1]), str(er[2]), ts)
            existing_counts[k] = existing_counts.get(k, 0) + 1

        # Legacy list stored newest-first via list.insert(0, ...); iterate reversed so
        # oldest rows get earlier IDs under ORDER BY acted_at DESC, id DESC.
        for item in reversed(raw_history):
            if not isinstance(item, dict):
                raise RuntimeError(
                    f"Malformed promotion history entry in trained_model "
                    f"id={row['trained_model_id']}"
                )
            alias = str(item.get("alias") or "").strip().lower()
            action = str(item.get("action") or "assigned").strip().lower()
            version = str(item.get("version") or "").strip()
            if alias not in _ALLOWED_ALIASES:
                raise RuntimeError(
                    f"Unsupported historical alias '{alias}' in trained_model "
                    f"id={row['trained_model_id']}"
                )
            if action not in _ALLOWED_ACTIONS:
                raise RuntimeError(
                    f"Unsupported historical action '{action}' in trained_model "
                    f"id={row['trained_model_id']}"
                )
            if not version:
                raise RuntimeError(
                    f"Missing historical version in trained_model id={row['trained_model_id']}"
                )

            prev_champ_raw = item.get("previous_champion_version")
            prev_champ = (
                str(prev_champ_raw).strip()
                if prev_champ_raw is not None and str(prev_champ_raw).strip()
                else None
            )
            actor_uuid = _parse_optional_uuid(item.get("acted_by_user_uuid"))
            if actor_uuid is None and item.get("acted_by_user_uuid") is not None:
                logger.warning(
                    "Invalid acted_by_user_uuid in historical event for model %s; storing NULL.",
                    row["model_uuid"],
                )
            acted_at = _parse_utc_timestamp(item.get("acted_at"), fallback_ts, row["model_uuid"])

            dedup_key = (alias, version, action, acted_at)
            if existing_counts.get(dedup_key, 0) > 0:
                existing_counts[dedup_key] -= 1
                continue

            conn.execute(
                events_table.insert().values(
                    uuid=uuid.uuid4(),
                    user_id=int(row["user_id"]),
                    trained_model_id=int(row["trained_model_id"]),
                    model_uuid=parsed_model_uuid,
                    registered_model_name=reg_name,
                    alias=alias,
                    version=version,
                    action=action,
                    previous_champion_version=prev_champ,
                    acted_by_user_uuid=actor_uuid,
                    acted_at=acted_at,
                )
            )


def upgrade() -> None:
    op.create_table(
        "model_promotion_events",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("uuid", sa.UUID(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("trained_model_id", sa.Integer(), nullable=True),
        sa.Column("model_uuid", sa.UUID(), nullable=True),
        sa.Column("registered_model_name", sa.String(length=255), nullable=False),
        sa.Column("alias", sa.String(length=32), nullable=False),
        sa.Column("version", sa.String(length=32), nullable=False),
        sa.Column("action", sa.String(length=32), nullable=False),
        sa.Column("previous_champion_version", sa.String(length=32), nullable=True),
        sa.Column("acted_by_user_uuid", sa.UUID(), nullable=True),
        sa.Column("acted_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "alias IN ('candidate', 'champion')",
            name="ck_model_promotion_events_alias",
        ),
        sa.CheckConstraint(
            "action IN ('assigned', 'removed')",
            name="ck_model_promotion_events_action",
        ),
        sa.ForeignKeyConstraint(
            ["trained_model_id"], ["trained_models.id"], ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_model_promotion_events_acted_at"),
        "model_promotion_events",
        ["acted_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_model_promotion_events_acted_by_user_uuid"),
        "model_promotion_events",
        ["acted_by_user_uuid"],
        unique=False,
    )
    op.create_index(
        op.f("ix_model_promotion_events_id"),
        "model_promotion_events",
        ["id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_model_promotion_events_model_uuid"),
        "model_promotion_events",
        ["model_uuid"],
        unique=False,
    )
    op.create_index(
        "ix_model_promotion_events_owner_model_acted",
        "model_promotion_events",
        ["user_id", "registered_model_name", "acted_at", "id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_model_promotion_events_registered_model_name"),
        "model_promotion_events",
        ["registered_model_name"],
        unique=False,
    )
    op.create_index(
        op.f("ix_model_promotion_events_trained_model_id"),
        "model_promotion_events",
        ["trained_model_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_model_promotion_events_user_id"),
        "model_promotion_events",
        ["user_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_model_promotion_events_uuid"),
        "model_promotion_events",
        ["uuid"],
        unique=True,
    )

    _backfill_from_trained_models()


def downgrade() -> None:
    op.drop_index(op.f("ix_model_promotion_events_uuid"), table_name="model_promotion_events")
    op.drop_index(op.f("ix_model_promotion_events_user_id"), table_name="model_promotion_events")
    op.drop_index(
        op.f("ix_model_promotion_events_trained_model_id"),
        table_name="model_promotion_events",
    )
    op.drop_index(
        op.f("ix_model_promotion_events_registered_model_name"),
        table_name="model_promotion_events",
    )
    op.drop_index(
        "ix_model_promotion_events_owner_model_acted",
        table_name="model_promotion_events",
    )
    op.drop_index(
        op.f("ix_model_promotion_events_model_uuid"), table_name="model_promotion_events"
    )
    op.drop_index(op.f("ix_model_promotion_events_id"), table_name="model_promotion_events")
    op.drop_index(
        op.f("ix_model_promotion_events_acted_by_user_uuid"),
        table_name="model_promotion_events",
    )
    op.drop_index(
        op.f("ix_model_promotion_events_acted_at"), table_name="model_promotion_events"
    )
    op.drop_table("model_promotion_events")
