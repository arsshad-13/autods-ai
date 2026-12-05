
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "AutoDS AI"
    APP_ENV: str = "development"
    DEBUG: bool = True
    DATABASE_URL: str
    ALLOWED_ORIGINS: str = "http://localhost:3000"
    API_V1_PREFIX: str = "/api/v1"

    # JWT Settings
    SECRET_KEY: str = "your-super-secret-key-for-development-only"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    # Upload Settings
    UPLOAD_DIR: str = "storage/uploads"
    MAX_UPLOAD_SIZE_MB: int = 100

    # MLflow Settings
    MLFLOW_ENABLED: bool = False
    MLFLOW_TRACKING_URI: str = "http://127.0.0.1:5000"
    MLFLOW_TRACKING_PORT: int = 5000
    MLFLOW_BACKEND_STORE_URI: str = ""
    MLFLOW_EXPERIMENT_PREFIX: str = "autods"
    MLFLOW_ARTIFACT_ROOT: str = "storage/mlflow-artifacts"
    MLFLOW_REQUEST_TIMEOUT_SECONDS: float = 3.0
    APP_VERSION: str = "0.1.0"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return cached application settings.

    DATABASE_URL is intentionally required and is loaded by Pydantic
    from the environment or the configured .env file.
    """
    return Settings()  # type: ignore[call-arg]
