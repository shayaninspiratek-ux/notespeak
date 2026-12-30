"""
Find the note in a photo (classic image processing, weeks 2-5).

Idea: the table/background touches the photo border, the note usually does not.
1. Learn the background colour from a thin strip around the border (Lab colour space).
2. Mark every pixel whose colour is far from the background.
3. Clean the mask with morphology (opening, closing) and keep the biggest blob.
4. Return a box around it. If nothing sensible is found, return None.
"""
import cv2
import numpy as np


def foreground_mask(img_bgr):
    """Mask (at reduced size) of pixels that do not look like the background, and the scale used."""
    h, w = img_bgr.shape[:2]
    s = 320 / max(h, w)
    small = cv2.GaussianBlur(cv2.resize(img_bgr, (int(w * s), int(h * s))), (5, 5), 0)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    sh, sw = lab.shape[:2]
    b = max(4, int(0.04 * min(sh, sw)))
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    mean = np.median(border, 0)
    cov = np.cov((border - mean).T) + np.eye(3) * 4.0
    d = lab.reshape(-1, 3) - mean
    dist = np.sqrt(np.einsum("ij,jk,ik->i", d, np.linalg.inv(cov), d)).reshape(sh, sw)
    mask = (dist > 3.0).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k, iterations=2)
    return mask, s


def find_note(img_bgr):
    mask, s = foreground_mask(img_bgr)
    sh, sw = mask.shape
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh, area = stats[i]
    frac = bw * bh / (sh * sw)
    if not (0.04 < frac < 0.85) or area < 0.35 * bw * bh:
        return None
    return int(x / s), int(y / s), int(bw / s), int(bh / s)


def crop_square(img_bgr, box, margin=0.15):
    """Square crop around the box (or the whole photo when box is None), padded by mirroring."""
    h, w = img_bgr.shape[:2]
    if box is None:
        cx, cy, side = w / 2, h / 2, max(h, w)
    else:
        x, y, bw, bh = box
        cx, cy, side = x + bw / 2, y + bh / 2, max(bw, bh) * (1 + 2 * margin)
    half = int(side / 2)
    pad = cv2.copyMakeBorder(img_bgr, half, half, half, half, cv2.BORDER_REFLECT)
    cx, cy = int(cx) + half, int(cy) + half
    return pad[cy - half:cy + half, cx - half:cx + half]
