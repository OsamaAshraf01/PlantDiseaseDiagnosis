"""Run trained Mask R-CNN over data/final/splits and save masked images.

Mirrors input folder structure:
    data/final/splits/train/images/x.jpg -> data/final/masked/train/images/x.jpg

Usage:
    python segmentation.py
"""

# ---------------------------------------------------------------------------
# Config (edit these)
# ---------------------------------------------------------------------------
INPUT_ROOT = "data/final/splits"
OUTPUT_ROOT = "data/final/masked"
MODEL_PATH = "maskrcnn_best.pth"
NUM_CLASSES = 2  # background + leaf (must match segmenter.py)

SCORE_THRESH = 0.5  # drop detections below this score
MASK_THRESH = 0.5   # binarize soft masks above this value

# Mask selection criteria. Change to switch behaviour.
# Options: "biggest_area" | "highest_score"
MASK_SELECTION = "biggest_area"

DEVICE = None  # None -> auto (cuda if available)

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import os

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from torchvision.transforms.functional import to_tensor

from segmenter import build_model


def select_mask(masks, scores, criterion=MASK_SELECTION):
    """Pick one instance index from N predictions, or None if empty.

    masks:  Tensor[N, H, W] (binary or soft)
    scores: Tensor[N]
    """
    if len(masks) == 0:
        return None
    if criterion == "biggest_area":
        areas = masks.reshape(len(masks), -1).sum(dim=1)
        return int(torch.argmax(areas))
    if criterion == "highest_score":
        return int(torch.argmax(scores))
    raise ValueError(f"Unknown MASK_SELECTION: {criterion!r}")


def segment_image(model, device, image_path):
    """Return binary (H, W) mask for the selected leaf, or None."""
    img = Image.open(image_path).convert("RGB")
    x = to_tensor(img).to(device)
    with torch.no_grad():
        out = model([x])[0]

    keep = out["scores"] >= SCORE_THRESH
    # keep only leaf class (label 1); 0 is background
    keep = keep & (out["labels"] == 1)
    if keep.sum() == 0:
        return None, img

    masks = (out["masks"][keep, 0] > MASK_THRESH)
    scores = out["scores"][keep]
    if masks.sum() == 0:
        return None, img

    idx = select_mask(masks, scores)
    if idx is None:
        return None, img
    return masks[idx].cpu().numpy().astype(bool), img


def main():
    device = DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = build_model(NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device).eval()
    print(f"Loaded {MODEL_PATH} (selection={MASK_SELECTION!r})")

    files = []
    for root, _, names in os.walk(INPUT_ROOT):
        for n in names:
            if n.lower().endswith(IMAGE_EXTS):
                files.append(os.path.join(root, n))
    files.sort()
    print(f"Found {len(files)} images under {INPUT_ROOT}")
    if not files:
        return

    n_masked, n_fallback = 0, 0
    for src in tqdm(files, desc="Segmenting"):
        rel = os.path.relpath(src, INPUT_ROOT)
        dst = os.path.join(OUTPUT_ROOT, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)

        mask, img = segment_image(model, device, src)
        arr = np.array(img)
        if mask is not None:
            arr = arr * mask[:, :, None]  # black out background
            n_masked += 1
        else:
            n_fallback += 1  # no confident leaf -> keep original
        Image.fromarray(arr).save(dst)

    print(f"Done: {n_masked} masked, {n_fallback} copied as-is -> {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
