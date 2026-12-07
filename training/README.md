# Training

Two independent tracks producing the weights consumed by `app/` (`segmenter.pth`, `classifier.pt` — both gitignored, download [here](https://drive.google.com/drive/folders/15nHotqcjewGlK3yVLr-L7Y4bWcvbx1pt?usp=sharing) if you skip training).

Dataset: https://app.roboflow.com/osama-ashraf-202301054/citrus-segmentation-final-q9iyz

## A. Disease classifier (ResNet-50) — notebook

- `training.ipynb` — preprocessing → training → evaluation of `resnet50` with retrained `fc` head (CrossEntropy + AdamW, early stopping). Uses `controllers/DataController` for loaders/splits.
- `controllers/` — `DataController`, `TrainingController`, `FilesController` (+ `BaseController`).
- `helpers/config.py` + `.env` — experiment config (`EXPERIMENT_ID`, `CLASSES_NAMES`, `EPOCHS`, `BATCH_SIZE`, `SPLITS_PERCENT`, dirs).
- Output: `classifier.pt` → copy to `app/src/` (`CLASSIFIER_PATH`).

```bash
# from training/
jupyter notebook training.ipynb
```

## B. Leaf segmenter (Mask R-CNN) — scripts

YOLO-seg input expected under `data/roboflow/train/` (`images/` + `labels/`). Edit config constants at the top of each script.

```bash
python segmenter.py     # train Mask R-CNN (50 epochs, early-stopping patience 5) -> maskrcnn_best.pth + training_history.{json,csv}
python evaluation.py    # val metrics (mean pixel IoU headline) + overlays -> eval_output/
python segmentation.py  # batch-mask data/final/splits -> data/final/masked (fallback: copy original if no leaf)
```

- `segmenter.py` — `YoloSegDataset`, `build_model()` (`maskrcnn_resnet50_fpn`), train/val split (`VAL_RATIO=0.15`, `SEED=42`).
- `evaluation.py` — keep `VAL_RATIO`/`SEED` in sync with `segmenter.py`; ranks best/worst-K by pixel IoU.
- `segmentation.py` — `MASK_SELECTION = "biggest_area" | "highest_score"`, `SCORE_THRESH` / `MASK_THRESH` (default 0.5).
- Output: `maskrcnn_best.pth` → copy to `app/src/segmenter.pth` (`SEGMENTER_PATH`).

Device defaults to auto (`cuda` if available) in all scripts.
