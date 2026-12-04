import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.auth import router as auth_router
from app.api.v1.datasets import router as datasets_router
from app.api.v1.experiments import router as experiments_router
from app.api.v1.health import router as health_router
from app.api.v1.inference import router as inference_router
from app.api.v1.registry import router as registry_router
from app.config import get_settings

# Setup basic logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    logger.info("Starting up %s...", settings.APP_NAME)

    # -----------------------------------------------------------------------
    # Recover stale background training/tuning jobs interrupted by restart
    # -----------------------------------------------------------------------
    from sqlalchemy import select, update

    from app.database import AsyncSessionLocal
    from app.models.trained_model import TrainedModel

    try:
        async with AsyncSessionLocal() as db:
            stmt = (
                update(TrainedModel)
                .where(TrainedModel.status.in_(["PENDING", "RUNNING"]))
                .values(
                    status="FAILED",
                    error_message="Training interrupted by server restart",
                )
                .execution_options(synchronize_session=False)
            )
            result = await db.execute(stmt)
            recovered_training = result.rowcount or 0

            tuning_stmt = select(TrainedModel).where(
                TrainedModel.metadata_info["tuning_status"].astext.in_(["QUEUED", "RUNNING"])
            )
            tuning_res = await db.execute(tuning_stmt)
            recovered_tuning = 0
            for rec in tuning_res.scalars().all():
                meta = dict(rec.metadata_info or {})
                meta["tuning_status"] = "FAILED"
                meta["tuning_error"] = "Tuning interrupted by server restart"
                meta["tuning_estimated_remaining_seconds"] = 0.0
                rec.metadata_info = meta
                recovered_tuning += 1

            await db.commit()
            if recovered_training > 0:
                logger.info(
                    "Recovered %d interrupted model training record(s).",
                    recovered_training,
                )
            if recovered_tuning > 0:
                logger.info(
                    "Recovered %d interrupted model tuning record(s).",
                    recovered_tuning,
                )
    except Exception:
        logger.exception(
            "Failed to recover stale model training/tuning records on startup. "
            "Continuing startup..."
        )

    yield
    logger.info("Shutting down %s...", settings.APP_NAME)


app = FastAPI(
    title=settings.APP_NAME,
    lifespan=lifespan,
)

# CORS configuration
origins = [origin.strip() for origin in settings.ALLOWED_ORIGINS.split(",")]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(health_router, prefix=settings.API_V1_PREFIX)
app.include_router(auth_router, prefix=settings.API_V1_PREFIX)
app.include_router(datasets_router, prefix=settings.API_V1_PREFIX)
app.include_router(inference_router, prefix=settings.API_V1_PREFIX)
app.include_router(experiments_router, prefix=settings.API_V1_PREFIX)
app.include_router(registry_router, prefix=settings.API_V1_PREFIX)

