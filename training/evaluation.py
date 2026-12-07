"""Evaluate the trained Mask R-CNN segmenter and show performance/results.

- Rebuilds the same validation split from the train folder (same VAL_RATIO
  and SEED as segmenter.py), loads BEST_MODEL_PATH and scores it.
- Reports the final model performance as one number: mean pixel IoU over
  val images (plus box/mask precision, recall, F1 for detail), saved to
  RESULTS_JSON.
- Ranks val images by per-image pixel IoU (foreground/background confusion
  over all pixels) and reports the best TOP_K and worst TOP_K cases
  (table + overlay figures + metrics JSON).
- Plots training curves from the segmenter history (if present).
- Saves NUM_SAMPLES side-by-side GT-vs-prediction overlay images.

Usage:
    python evaluation.py
"""

# ---------------------------------------------------------------------------
# Configuration (keep VAL_RATIO / SEED in sync with segmenter.py)
# ---------------------------------------------------------------------------
DATA_ROOT = "data/roboflow/train"
VAL_RATIO = 0.15
SEED = 42
BEST_MODEL_PATH = "maskrcnn_best.pth"
HISTORY_JSON_PATH = "training_history.json"

SCORE_THRESH = 0.5   # keep predictions with score >= this
IOU_THRESH = 0.5     # a prediction matches a GT box if box IoU >= this
NUM_SAMPLES = 8      # overlay figures to save
TOP_K = 5            # best/worst val cases to report (ranked by per-image pixel IoU)
OUTPUT_DIR = "eval_output"
RESULTS_JSON = "eval_output/metrics.json"
BATCH_SIZE = 4
NUM_WORKERS = 4
DEVICE = None        # None -> auto (cuda if available)

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import random_split
from tqdm.auto import tqdm  # notebook-friendly: widgets in Jupyter, plain bar in terminal

from segmenter import NUM_CLASSES, YoloSegDataset, build_model, collate_fn


# ---------------------------------------------------------------------------
# Metric helpers (pure numpy)
# ---------------------------------------------------------------------------
def box_iou(a, b):
    """IoU of two boxes in xyxy format."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def mask_iou(a, b):
    """IoU of two boolean/binary masks."""
    a = a.astype(bool)
    b = b.astype(bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else 0.0


def pixel_scores(pred_masks, gt_masks):
    """Pixel-level confusion of foreground (union of masks) vs background.

    Returns dict with pixel tp/fp/fn, precision, recall, IoU and Dice.
    Foreground missed by the model (classified as background) counts as
    fn; background wrongly marked foreground counts as fp.
    """
    shape = (pred_masks.shape[1:] if len(pred_masks)
             else gt_masks.shape[1:] if len(gt_masks) else None)
    if shape is None:
        return {"tp": 0, "fp": 0, "fn": 0, "precision": 1.0,
                "recall": 1.0, "iou": 1.0, "dice": 1.0}
    pred_fg = (pred_masks.any(axis=0) if len(pred_masks)
               else np.zeros(shape, dtype=bool))
    gt_fg = (gt_masks.any(axis=0) if len(gt_masks)
             else np.zeros(shape, dtype=bool))
    tp = int(np.logical_and(pred_fg, gt_fg).sum())
    fp = int(np.logical_and(pred_fg, ~gt_fg).sum())
    fn = int(np.logical_and(~pred_fg, gt_fg).sum())
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision,
            "recall": recall, "iou": iou, "dice": dice}


def match_image(pred_boxes, pred_masks, gt_boxes, gt_masks):
    """Greedy match of predictions to GT by box IoU.

    Returns (tp, fp, fn, matched_mask_ious).
    """
    matched_gt = set()
    tp = 0
    mask_ious = []
    # best-first: caller should pass predictions sorted by score
    for i, pb in enumerate(pred_boxes):
        best_j, best_iou = -1, IOU_THRESH
        for j, gb in enumerate(gt_boxes):
            if j in matched_gt:
                continue
            iou = box_iou(pb, gb)
            if iou >= best_iou:
                best_iou, best_j = iou, j
        if best_j >= 0:
            matched_gt.add(best_j)
            tp += 1
            if (i < len(pred_masks) and best_j < len(gt_masks)
                    and pred_masks[i].shape == gt_masks[best_j].shape):
                mask_ious.append(mask_iou(pred_masks[i], gt_masks[best_j]))
        # else: false positive (counted below via tp)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn, mask_ious


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def filter_outputs(out):
    """Apply SCORE_THRESH and sort predictions by score (desc)."""
    scores = out["scores"].cpu().numpy()
    keep = scores >= SCORE_THRESH
    order = scores[keep].argsort()[::-1]
    boxes = out["boxes"].cpu().numpy()[keep][order]
    masks = out["masks"].cpu().numpy()[keep][order, 0] > 0.5
    return boxes, masks
def save_overlay(img_tensor, gt_masks, pred_masks, path):
    """Side-by-side image: GT masks (green) vs predicted masks (red)."""
    img = (img_tensor.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    canvas = np.zeros_like(img)
    for m in gt_masks:
        canvas[m.astype(bool)] = [0, 255, 0]
    gt_view = np.clip(img * 0.5 + canvas * 0.5, 0, 255).astype(np.uint8)
    canvas[:] = 0
    for m in pred_masks:
        canvas[m.astype(bool)] = [255, 0, 0]
    pred_view = np.clip(img * 0.5 + canvas * 0.5, 0, 255).astype(np.uint8)
    side = np.concatenate([gt_view, pred_view], axis=1)
    Image.fromarray(side).save(path)


def plot_history(path, out_path):
    """Plot train/val loss curves from the segmenter history file."""
    if not os.path.exists(path):
        print(f"No history file at {path}, skipping curve plot.")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(path) as f:
        history = json.load(f)
    epochs = [r["epoch"] for r in history]
    plt.figure()
    plt.plot(epochs, [r["train_loss"] for r in history], label="train_loss")
    plt.plot(epochs, [r["val_loss"] for r in history], label="val_loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved training curves to {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    device = DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    plot_history(HISTORY_JSON_PATH,
                 os.path.join(OUTPUT_DIR, "training_curves.png"))

    if not os.path.exists(BEST_MODEL_PATH):
        raise FileNotFoundError(
            f"Best model not found at {BEST_MODEL_PATH}. "
            "Train with segmenter.py first.")

    full = YoloSegDataset(DATA_ROOT)
    n_val = max(1, int(len(full) * VAL_RATIO))
    gen = torch.Generator().manual_seed(SEED)
    _, val_set = random_split(full, [len(full) - n_val, n_val], generator=gen)
    loader = torch.utils.data.DataLoader(
        val_set, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, collate_fn=collate_fn)
    print(f"Evaluating {len(val_set)} val images on {device}")

    model = build_model(NUM_CLASSES)
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
    model.to(device).eval()

    TP = FP = FN = 0
    all_mask_ious = []
    n_gt_total = n_pred_total = 0
    records = []  # per-image results for best/worst-K ranking

    with torch.no_grad():
        for batch_i, (images, targets) in enumerate(
                tqdm(loader, desc="Evaluating")):
            images = [im.to(device) for im in images]
            outputs = model(images)
            for k, (out, tgt) in enumerate(zip(outputs, targets)):
                pb, pm = filter_outputs(out)
                gb = tgt["boxes"].cpu().numpy()
                gm = tgt["masks"].cpu().numpy() > 0

                tp, fp, fn, miou = match_image(pb, pm, gb, gm)
                TP, FP, FN = TP + tp, FP + fp, FN + fn
                all_mask_ious.extend(miou)
                n_gt_total += len(gb)
                n_pred_total += len(pb)

                p = tp / (tp + fp) if tp + fp else 0.0
                r = tp / (tp + fn) if tp + fn else 0.0
                f = 2 * p * r / (p + r) if p + r else 0.0
                pix = pixel_scores(pm, gm)
                pos = batch_i * BATCH_SIZE + k
                records.append({
                    "pos": pos,
                    "file": full.files[val_set.indices[pos]],
                    "n_gt": len(gb),
                    "n_pred": len(pb),
                    "matched": tp,
                    "precision": p,
                    "recall": r,
                    "f1": f,
                    "mean_mask_iou": float(np.mean(miou)) if miou else 0.0,
                    "pix_tp": pix["tp"],
                    "pix_fp": pix["fp"],
                    "pix_fn": pix["fn"],
                    "pix_precision": pix["precision"],
                    "pix_recall": pix["recall"],
                    "pix_iou": pix["iou"],
                    "pix_dice": pix["dice"],
                })

                if pos < NUM_SAMPLES:
                    save_overlay(
                        images[k].cpu(), gm, pm,
                        os.path.join(OUTPUT_DIR, f"sample_{pos:03d}.png"))

    precision = TP / (TP + FP) if TP + FP else 0.0
    recall = TP / (TP + FN) if TP + FN else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    mean_miou = float(np.mean(all_mask_ious)) if all_mask_ious else 0.0
    # Headline number: mean pixel IoU across val images.
    mean_pixel_iou = float(np.mean([r["pix_iou"] for r in records]))

    metrics = {
        "val_images": len(val_set),
        "score_thresh": SCORE_THRESH,
        "iou_thresh": IOU_THRESH,
        "mean_pixel_iou": mean_pixel_iou,
        "gt_instances": n_gt_total,
        "pred_instances": n_pred_total,
        "matched": TP,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_matched_mask_iou": mean_miou,
    }

    # Best-K / worst-K val cases, ranked by per-image pixel IoU
    # (foreground/background confusion over all pixels; missed foreground
    # and false foreground both lower the score). Pixel Dice tie-breaks.
    rank_key = lambda r: (r["pix_iou"], r["pix_dice"])
    best_k = sorted(records, key=rank_key, reverse=True)[:TOP_K]
    worst_k = sorted(records, key=rank_key)[:TOP_K]
    metrics["best_k"] = best_k
    metrics["worst_k"] = worst_k
    with torch.no_grad():
        for name, cases in (("best", best_k), ("worst", worst_k)):
            case_dir = os.path.join(OUTPUT_DIR, name)
            os.makedirs(case_dir, exist_ok=True)
            for rank, case in enumerate(cases, 1):
                img, tgt = val_set[case["pos"]]
                out = model([img.to(device)])[0]
                pb, pm = filter_outputs(out)
                gm = tgt["masks"].numpy() > 0
                save_overlay(
                    img, gm, pm,
                    os.path.join(case_dir, f"{rank}_{case['file']}.png"))
    with open(RESULTS_JSON, "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n--- Evaluation results "
          f"(IoU>={IOU_THRESH}, score>={SCORE_THRESH}) ---")
    print(f"FINAL SCORE (mean pixel IoU): {mean_pixel_iou:.4f}")
    print(f"Val images:        {len(val_set)}")
    print(f"GT / pred / match: {n_gt_total} / {n_pred_total} / {TP}")
    print(f"Precision:         {precision:.4f}")
    print(f"Recall:            {recall:.4f}")
    print(f"F1:                {f1:.4f}")
    print(f"Mean matched mask IoU: {mean_miou:.4f}")

    for title, cases in ((f"Best {TOP_K}", best_k),
                         (f"Worst {TOP_K}", worst_k)):
        print(f"\n--- {title} val cases (by per-image pixel IoU) ---")
        for c in cases:
            print(f"{c['file']}: pixIoU={c['pix_iou']:.3f} "
                  f"Dice={c['pix_dice']:.3f} "
                  f"fg_missed={c['pix_fn']} bg_as_fg={c['pix_fp']} "
                  f"match={c['matched']}/{c['n_gt']} "
                  f"(pred={c['n_pred']})")

    print(f"\nSaved metrics to {RESULTS_JSON}")
    print(f"Saved {min(NUM_SAMPLES, len(val_set))} overlays "
          f"(left=GT green, right=pred red) to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
