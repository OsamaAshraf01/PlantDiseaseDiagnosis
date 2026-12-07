from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
from typing import Literal

# Resolve locations relative to this file so the app works
# regardless of the current working directory.
SRC_DIR = Path(__file__).resolve().parent
APP_DIR = SRC_DIR.parent

import sys

# Ensure `import src.*` works even when launched from src/ (CWD=src).
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # app/.env always loads; CWD .env (if different) overrides it.
        env_file=(str(APP_DIR / ".env"), ".env"),
        extra="ignore",
    )

    # ---- metadata ----
    APP_NAME:str = Field(default="vision-model")
    MODEL_NAME: str = Field(min_length=1)
    MODEL_VERSION: str = Field(default="1.0")

    # ---- default paths ----
    SEGMENTER_PATH: str = Field(default="segmenter.pth")
    CLASSIFIER_PATH: str = Field(default="classifier.pt")

    # ---- training info ----
    CLASSES_NAMES: list[str] = Field(min_length=1)
    NORMALIZATION_MEAN: list[float] = Field(default=[0.0, 0.0, 0.0], min_length=3, max_length=3)
    NORMALIZATION_STD: list[float] = Field(default=[1.0, 1.0, 1.0], min_length=3, max_length=3)

    # ---- inference defaults ----
    DEVICE: Literal['cuda', 'cpu']
    SCORE_THRESH: float = Field(default=0.5, ge=0.0, le=1.0)
    MASK_THRESH: float = Field(default=0.5, ge=0.0, le=1.0)
    IMG_SIZE: int = 224
    STORE_MAX_ITEMS: int = 50

    # ---- backbone integration ----
    BACKEND_URL: str | None = None
    BACKEND_API_KEY: str | None = None


settings = Settings() # type: ignore[call-arg]
