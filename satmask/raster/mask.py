from typing import Tuple

import numpy as np

# OpenCV is optional for environments without it (tests/CI may skip it)
try:
    import cv2
except Exception:  # pragma: no cover - executed when OpenCV is not installed
    cv2 = None
    from PIL import Image, ImageDraw


def create_blank_mask(width: int, height: int) -> np.ndarray:
    return np.zeros((height, width), dtype=np.uint8)


def draw_trail(
    mask: np.ndarray,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    trail_width: int = 3,
):
    """Draws an anti-aliased line between p1 and p2 into mask (binary 0/255)."""
    x1, y1 = int(round(p1[0])), int(round(p1[1]))
    x2, y2 = int(round(p2[0])), int(round(p2[1]))
    if cv2 is not None:
        cv2.line(
            mask,
            (x1, y1),
            (x2, y2),
            color=255,
            thickness=trail_width,
            lineType=cv2.LINE_AA,
        )
    else:
        # fallback using PIL ImageDraw
        img = Image.fromarray(mask)
        draw = ImageDraw.Draw(img)
        draw.line((x1, y1, x2, y2), fill=255, width=trail_width)
        mask[:] = np.array(img)
    # ensure binary
    mask[mask > 0] = 255


def save_mask_png(path: str, mask: np.ndarray) -> None:
    if cv2 is not None:
        cv2.imwrite(path, mask)
    else:
        # fallback to PIL
        Image.fromarray(mask).save(path)


def overlay_mask_on_image(
    image_path: str, mask: np.ndarray, out_path: str, alpha: float = 0.5
) -> None:
    """Overlay binary mask on image and save as PNG.

    Currently supports PNG/JPEG input or FITS (if extension is .fits) by loading with OpenCV or astropy.
    """
    import os

    from astropy.io import fits
    from PIL import Image

    # load image
    ext = os.path.splitext(image_path)[1].lower()
    if ext == ".fits":
        with fits.open(image_path) as hdul:
            data = hdul[0].data
            # normalize to 0-255 for visualization
            arr = data if data is not None else np.zeros_like(mask)
            arr = arr.astype(float)
            if arr.max() > arr.min():
                denom = arr.max() - arr.min()
                arr = 255.0 * (arr - arr.min()) / denom
            img = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    else:
        img = Image.open(image_path).convert("RGB")

    mask_img = Image.fromarray(
        (mask > 0).astype(np.uint8) * 255
    ).convert("L")
    red = Image.new("RGB", img.size, (255, 0, 0))
    blended = Image.composite(red, img, mask_img)
    out = Image.blend(img, blended, alpha)
    out.save(out_path)


def compute_overlap_metrics(gt_mask: np.ndarray, pred_mask: np.ndarray) -> dict:
    """Compute simple overlap metrics between boolean masks.

    Returns dictionary with IoU, precision, recall, and F1.
    """
    gt = gt_mask.astype(bool)
    pr = pred_mask.astype(bool)

    tp = np.logical_and(gt, pr).sum()
    fp = np.logical_and(np.logical_not(gt), pr).sum()
    fn = np.logical_and(gt, np.logical_not(pr)).sum()

    union = np.logical_or(gt, pr).sum()
    if union > 0:
        iou = tp / union
    else:
        iou = 1.0 if not (gt.any() or pr.any()) else 0.0

    if (tp + fp) > 0:
        precision = tp / (tp + fp)
    else:
        precision = 1.0 if tp == 0 and fp == 0 else 0.0

    if (tp + fn) > 0:
        recall = tp / (tp + fn)
    else:
        recall = 1.0 if tp == 0 and fn == 0 else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }
