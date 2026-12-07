from pydantic_settings import BaseSettings, SettingsConfigDict
from .decorators import singleton

@singleton
class Settings(BaseSettings):
    EXPERIMENT_ID: int
    EXPERIMENT_DESDCRIPTION: str

    RAW_DATA_DIR: str
    PROCESSED_IMAGES_DIR: str
    CLASSES_NAMES: list[str]

    EPOCHS: int
    BATCH_SIZE: int
    EARLY_STOPPING_PATIENCE: int
    LOSS_FUNCTION: str
    SPLITS_PERCENT: str

    EVALUATION_RESULTS_DIR: str

    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8')