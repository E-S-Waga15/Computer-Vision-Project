"""refine.py: محاذاة الشبكة على الحروف نفسها (وليس على الإطار).

الإطار المطبوع قد يبعد عن أول عمود بهامش، فتنزاح الخلايا. نأخذ مراكز الحروف بعد الـ Warp
ونلائم عليها شبكة منتظمة (Least Squares مع حذف الشواذ): x = a + b * (col + 0.5) وكذلك y.
"""

import cv2 as cv
import numpy as np

from .vision import CELL, binary, warp


def _fit(centers, count):
    """يعيد (البداية a، طول الخلية b) على محور واحد، أو None إذا الملاءمة غير موثوقة."""
    a, b = 0.0, float(CELL)
    keep = np.ones(len(centers), bool)
    for _ in range(4):
        index = np.clip(np.round((centers - a) / b - 0.5), 0, count - 1) + 0.5
        if keep.sum() < 2 * count or len(np.unique(index[keep])) < count - 1:
            return None
        b, a = np.polyfit(index[keep], centers[keep], 1)
        keep = np.abs(centers - (a + b * index)) < 0.22 * CELL
    ok = keep.mean() > 0.75 and 0.8 * CELL < b < 1.2 * CELL and abs(a) < 0.7 * CELL
    return (a, b) if ok else None


def align(gray, quad, rows, cols, passes=2):
    """يعيد رباعياً جديداً تطابق خلاياه أماكن الحروف، أو None إذا الدليل غير كافٍ (يد/بلور)."""
    q = np.float32(quad)
    for _ in range(passes):
        patch, H = warp(gray, q, rows, cols)
        mask = binary(patch)
        stats = cv.connectedComponentsWithStats(mask)[2][1:]
        x, y, w, h = stats[:, :4].T
        keep = (
            (h >= 0.3 * CELL) & (h <= 0.95 * CELL) & (w <= 0.95 * CELL)
            & (x > 1) & (y > 1)
            & (x + w < mask.shape[1] - 1) & (y + h < mask.shape[0] - 1)
        )
        if keep.sum() < 0.6 * rows * cols:
            return None
        fx = _fit((x + w / 2.0)[keep], cols)
        fy = _fit((y + h / 2.0)[keep], rows)
        if fx is None or fy is None:
            return None
        (ax, bx), (ay, by) = fx, fy
        rect = np.float32(
            [[ax, ay], [ax + cols * bx, ay], [ax + cols * bx, ay + rows * by], [ax, ay + rows * by]]
        )
        q = cv.perspectiveTransform(rect[None], np.linalg.inv(H))[0].astype("f")
    return q
