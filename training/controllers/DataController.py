from sklearn.model_selection import GroupShuffleSplit
import cv2, os, numpy as np
from controllers import FilesController
from helpers.decorators import singleton
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

from .BaseController import BaseController
from .TrainingController import TrainingController
import torch

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

train_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.4, border_mode=cv2.BORDER_CONSTANT, value=[0, 0, 0]),
    # A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),

    A.LongestMaxSize(max_size=224),
    A.PadIfNeeded(min_height=224, min_width=224, border_mode=cv2.BORDER_CONSTANT, value=[0, 0, 0]),
    A.Normalize(MEAN, STD),
    ToTensorV2(),
])
eval_transform = A.Compose([
    A.LongestMaxSize(max_size=224),
    A.PadIfNeeded(min_height=224, min_width=224, border_mode=cv2.BORDER_CONSTANT, value=[0, 0, 0]),
    A.Normalize(MEAN, STD),
    ToTensorV2(),
])

def denormalize(img_tensor, mean=MEAN, std=STD):
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    return img_tensor.cpu() * std + mean

class CustomDataset(Dataset):
    def __init__(self, images_directories, transform, classes_codes=None):
        self.images_directories = images_directories
        self.transform = transform
        if classes_codes is None:
            self.training_controller = TrainingController()
            self.classes_codes = self.training_controller.get_classes_codes()
        else:
            self.classes_codes = classes_codes


    def __len__(self):
        return len(self.images_directories)

    @staticmethod
    def parse_class_name(path):
        # final/masked layout: <split>/images/<Class>_<group>_<idx>.jpg
        # class itself may contain spaces (e.g. "Black Spot", "Root Rot")
        return os.path.basename(path).rsplit('_', 2)[0]

    def _load_label(self, index):
        dir = self.images_directories[index]
        class_name = self.parse_class_name(dir)
        try:
            label = self.classes_codes[class_name]
        except KeyError:
            raise ValueError(f"Unknown class '{class_name}' parsed from: {dir}")

        return label

    def _load_img(self, index):
        dir = self.images_directories[index]
        img = cv2.imread(dir)
        if img is None:
            raise ValueError(f"Failed to read image: {dir}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def __getitem__(self, index):
        img = self._load_img(index)
        img = self.transform(image=img)["image"]

        label = self._load_label(index)
        return img, label

    def get_what_model_see(self, index:int, normalized:bool=False):
        img = self._load_img(index)
        img = self.transform(image=img)["image"]

        if not normalized:
            img = denormalize(img)

        return img


@singleton
class DataController(BaseController):
    def __init__(self) -> None:
        super().__init__()
        self.datasets = None
        self.dataloaders = None
        self.files_controller = FilesController()
        self.training_controller = TrainingController()


    def _get_group_id(self, path):
        filename = os.path.basename(path)
        return filename.rsplit('_', 2)[1]

    def _split_images_dir(self, split: str):
        processed_images_dir = self.app_settings.PROCESSED_IMAGES_DIR
        return os.path.join(processed_images_dir, split, 'images')

    def _has_predefined_splits(self) -> bool:
        return all(
            os.path.isdir(self._split_images_dir(s))
            for s in ('train', 'valid', 'test')
        )

    def _build_datasets_from_predefined_splits(self):
        extensions = ['.jpg', '.png', '.jpeg']

        split_paths = {}
        for split in ('train', 'valid', 'test'):
            files = self.files_controller.get_all_files(self._split_images_dir(split), extensions)
            split_paths[split] = sorted(files.tolist())

        # classes are derived from the filenames actually present in
        # data/final/masked/{train,valid,test}/images
        all_paths = split_paths['train'] + split_paths['valid'] + split_paths['test']
        classes_names = sorted({CustomDataset.parse_class_name(p) for p in all_paths})
        classes_codes = {name: idx for idx, name in enumerate(classes_names)}

        self.classes_names = classes_names
        self.classes_codes = classes_codes
        self.datasets = {
            'train': CustomDataset(split_paths['train'], train_transform, classes_codes),
            'valid': CustomDataset(split_paths['valid'], eval_transform, classes_codes),
            'test': CustomDataset(split_paths['test'], eval_transform, classes_codes),
        }

    def get_classes_names(self) -> list:
        if getattr(self, 'classes_names', None) is None:
            self.get_dataset('train')
        if getattr(self, 'classes_names', None) is None:
            # legacy fallback path (no predefined splits on disk):
            # classes come from TrainingController
            self.classes_names = self.training_controller.get_classes_names()
        return self.classes_names

    def get_classes_codes(self) -> dict:
        if getattr(self, 'classes_codes', None) is None:
            self.get_dataset('train')
        if getattr(self, 'classes_codes', None) is None:
            self.classes_codes = self.training_controller.get_classes_codes()
        return self.classes_codes

    def get_dataset(self, split:str) -> CustomDataset:
        if self.datasets is not None and split in self.datasets:
            return self.datasets[split]
        if self.datasets is None:
            self.datasets = dict()

        # Preferred path: respect the on-disk train/valid/test splits
        # under data/final/masked/{train,valid,test}/images
        if self._has_predefined_splits():
            self._build_datasets_from_predefined_splits()
            return self.datasets[split]

        processed_images_dir = self.app_settings.PROCESSED_IMAGES_DIR
        all_files_names = self.files_controller.get_all_files(processed_images_dir, ['.jpg', '.png', '.jpeg'])
        groups = np.array([self._get_group_id(p) for p in all_files_names])

        gss_test = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
        trainval_idx, test_idx = next(gss_test.split(all_files_names, groups=groups))

        gss_val = GroupShuffleSplit(n_splits=1, test_size=0.1/(1-0.1), random_state=42)  # ~10% of original
        train_idx, val_idx = next(gss_val.split(
            all_files_names[trainval_idx], groups=groups[trainval_idx]
        ))

        train_paths = all_files_names[trainval_idx][train_idx]
        val_paths = all_files_names[trainval_idx][val_idx]
        test_paths = all_files_names[test_idx]

        train_groups = set(groups[trainval_idx][train_idx])
        val_groups = set(groups[trainval_idx][val_idx])
        test_groups = set(groups[test_idx])

        assert not (train_groups & val_groups), "train/val group overlap"
        assert not (train_groups & test_groups), "train/test group overlap"
        assert not (val_groups & test_groups), "val/test group overlap"

        self.datasets['train'] = CustomDataset(list(train_paths), train_transform)
        self.datasets['valid'] = CustomDataset(list(val_paths), eval_transform)
        self.datasets['test'] = CustomDataset(list(test_paths), eval_transform)

        
        return self.datasets[split]


    def get_data_loader(self, split, batch_size=None) -> DataLoader:
        if batch_size is None:
            batch_size = self.app_settings.BATCH_SIZE

        if self.dataloaders is not None and (split, batch_size) in self.dataloaders:
            return self.dataloaders[(split, batch_size)]
        if self.dataloaders is None:
            self.dataloaders = dict()

        train_dataset = self.get_dataset('train')
        val_dataset = self.get_dataset('valid')
        test_dataset = self.get_dataset('test')

        self.dataloaders[('train', batch_size)] = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
        self.dataloaders[('valid', batch_size)] = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
        self.dataloaders[('test', batch_size)] = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

        return self.dataloaders[(split, batch_size)]


    def get_groups(self):
        processed_images_dir = self.app_settings.PROCESSED_IMAGES_DIR
        all_files_names = self.files_controller.get_all_files(processed_images_dir, ['.jpg', '.png', '.jpeg'])
        groups = np.array([self._get_group_id(p) for p in all_files_names])

        return groups