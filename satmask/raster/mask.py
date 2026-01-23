from typing import Tuple

import cv2
import numpy as np


def create_blank_mask(width: int, height: int) -> np.ndarray:
    return np.zeros((height, width), dtype=np.uint8)


def draw_trail(mask: np.ndarray, p1: Tuple[float, float], p2: Tuple[float, float], trail_width: int = 3):
    """Draws an anti-aliased line between p1 and p2 into mask (binary 0/255)."""
    x1, y1 = int(round(p1[0])), int(round(p1[1]))
    x2, y2 = int(round(p2[0])), int(round(p2[1]))
    cv2.line(mask, (x1, y1), (x2, y2), color=255, thickness=trail_width, lineType=cv2.LINE_AA)
    # ensure binary
    mask[mask > 0] = 255


def save_mask_png(path: str, mask: np.ndarray) -> None:
    cv2.imwrite(path, mask)
