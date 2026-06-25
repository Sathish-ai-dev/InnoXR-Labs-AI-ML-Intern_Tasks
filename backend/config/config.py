import os
import logging
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

class Settings(BaseSettings):
    DATABASE_URL: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/person_reid",
        validation_alias="DATABASE_URL"
    )
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    MOCK_INFERENCE: bool = True
    CAMERA_HEIGHT_CM: float = 200.0
    CAMERA_PITCH_DEG: float = 15.0
    CAMERA_FOCAL_LENGTH_PX: float = 800.0
    REID_THRESHOLD: float = 0.80
    VIDEO_SOURCE: str = "0"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()

# Setup logging
def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler()
        ]
    )
    # Reduce logs from third parties
    logging.getLogger("ultralytics").setLevel(logging.WARNING)

setup_logging()
logger = logging.getLogger("reid_system")
