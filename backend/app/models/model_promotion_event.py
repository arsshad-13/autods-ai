"""SQLAlchemy model for append-only MLflow model alias promotion audit history."""

import uuid
from datetime import datetime, timezone

from sqlalchemy import CheckConstraint, Column, DateTime, ForeignKey, Index, Integer, String
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship

from app.database import Base


class ModelPromotionEvent(Base):
    """
    Append-only audit record capturing MLflow Model Registry alias changes.

    Each alias assignment or removal persists an immutable PostgreSQL row owned
    by ``user_id``. ``trained_model_id`` uses ``ON DELETE SET NULL`` so historical
    audit entries survive if a dataset is re-trained and replaces ``TrainedModel``
    rows, while ``acted_by_user_uuid`` remains nullable for backfilled legacy
    events whose original actor is unknown.
    """

    __tablename__ = "model_promotion_events"
    __table_args__ = (
        CheckConstraint(
            "alias IN ('candidate', 'champion')",
            name="ck_model_promotion_events_alias",
        ),
        CheckConstraint(
            "action IN ('assigned', 'removed')",
            name="ck_model_promotion_events_action",
        ),
        Index(
            "ix_model_promotion_events_owner_model_acted",
            "user_id",
            "registered_model_name",
            "acted_at",
            "id",
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    uuid = Column(
        UUID(as_uuid=True),
        default=uuid.uuid4,
        unique=True,
        index=True,
        nullable=False,
    )

    user_id = Column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    trained_model_id = Column(
        Integer,
        ForeignKey("trained_models.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    model_uuid = Column(
        UUID(as_uuid=True),
        nullable=True,
        index=True,
    )

    registered_model_name = Column(String(255), nullable=False, index=True)
    alias = Column(String(32), nullable=False)
    version = Column(String(32), nullable=False)
    action = Column(String(32), nullable=False)
    previous_champion_version = Column(String(32), nullable=True)

    # Nullable strictly so historical backfill never misattributes unknown actors.
    acted_by_user_uuid = Column(
        UUID(as_uuid=True),
        nullable=True,
        index=True,
    )

    acted_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )

    # Relationships
    user = relationship("User", backref="model_promotion_events")
    trained_model = relationship("TrainedModel", backref="promotion_events")
