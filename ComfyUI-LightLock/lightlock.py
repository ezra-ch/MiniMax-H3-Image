"""Light Lock core: frequency-separation lock of a source's broad light/colour
onto a result frame, with optical-flow registration.

Port of steppe_edit/r2v_hires/locktest/lightlock_fixed.py:

  1. original is LANCZOS-resized (PIL) to result's size when shapes differ.
  2. sigma = 12 * min(w, h) / 2048 (auto D blur; overridable).
  3. Farneback flow result -> original on Rec.601 luminance; original warped
     onto result's grid (cubic, reflect border).
  4. D = blur(warped, sigma) - blur(result, sigma) per channel.
  5. out = clip(result + blur(D, sigma_big), 0, 255).
"""

import cv2
import numpy as np
from PIL import Image

GW = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def lock_u8(result_u8: np.ndarray, original_u8: np.ndarray, sigma_big: float, sigma: float) -> np.ndarray:
    """Lock one RGB frame pair. Inputs and output are uint8 HxWx3, as in the script."""
    result = result_u8.astype(np.float64)
    original = original_u8.astype(np.float64)

    if original.shape != result.shape:  # original scaled up to the result's size first
        h, w = result.shape[:2]
        original = np.asarray(
            Image.fromarray(original_u8).resize((w, h), Image.LANCZOS), dtype=np.float64
        )

    h, w = result.shape[:2]
    if sigma <= 0:
        sigma = 12.0 * min(w, h) / 2048.0

    # 1. register: flow result -> original, warp the original onto the result's grid
    rl = result @ GW
    ol = original @ GW
    flow = cv2.calcOpticalFlowFarneback(
        rl.astype(np.float32), ol.astype(np.float32), None, 0.5, 5, 41, 3, 7, 1.5, 0
    )
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    warped = cv2.remap(
        original, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT
    )

    # 2. broad-only light drift from the registered low band
    d = cv2.GaussianBlur(warped, (0, 0), sigma) - cv2.GaussianBlur(result, (0, 0), sigma)
    return np.clip(result + cv2.GaussianBlur(d, (0, 0), sigma_big), 0, 255).astype(np.uint8)