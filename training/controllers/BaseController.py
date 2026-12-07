from abc import ABC
from helpers.config import Settings

class BaseController(ABC):
    def __init__(self) -> None:
        self.app_settings = Settings() # type: ignore
