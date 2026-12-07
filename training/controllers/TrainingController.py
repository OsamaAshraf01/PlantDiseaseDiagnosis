from .BaseController import BaseController
from helpers.decorators import singleton

@singleton
class TrainingController(BaseController):
    def __init__(self) -> None:
        super().__init__()

    def get_classes_names(self) -> list[str]:
        return sorted(self.app_settings.CLASSES_NAMES)


    def get_classes_codes(self) -> dict[str, int]:
        classes_names = self.get_classes_names()
        classes_codes = {class_name:idx for idx, class_name in enumerate(classes_names)}
        return classes_codes