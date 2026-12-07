from .BaseController import BaseController
import os, numpy as np
from helpers.decorators import singleton
from typing import Optional


@singleton
class FilesController(BaseController):
    def __init__(self) -> None:
        super().__init__()


    def get_all_files(self, path:str, extensions:Optional[list[str]]=None) -> np.ndarray:
        all_files = []

        for dirpath, _, filenames in os.walk(path):
            for filename in filenames:
                if extensions is None or os.path.splitext(filename)[1] in extensions:
                    full_path = os.path.join(dirpath, filename)
                    all_files.append(full_path)

        return np.array(all_files)
