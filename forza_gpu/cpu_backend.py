from __future__ import annotations

import math

import numpy as np


class CpuBackend:
    name = "cpu-reference"

    def __init__(self, target: np.ndarray, initial: np.ndarray, alpha: int = 255):
        self.target = np.ascontiguousarray(target.astype(np.uint8))
        self.current = np.ascontiguousarray(initial.astype(np.uint8))
        self.height, self.width, _ = self.target.shape
        self.alpha = int(alpha)

    def score_candidates(self, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scores = np.empty((len(candidates),), dtype=np.float32)
        colors = np.empty((len(candidates), 4), dtype=np.uint8)
        for index, candidate in enumerate(candidates):
            score, color = _score_one(self.target, self.current, candidate, self.alpha)
            scores[index] = score
            colors[index] = color
        return scores, colors

    def apply_shape(self, candidate: np.ndarray, color: np.ndarray) -> None:
        x0, y0, x1, y1 = _bounds(candidate, self.width, self.height)
        if x1 <= x0 or y1 <= y0:
            return
        cx, cy, rx, ry, angle = [float(v) for v in candidate]
        cos_a = math.cos(math.radians(angle))
        sin_a = math.sin(math.radians(angle))
        blend = self.alpha / 255.0
        inv_blend = 1.0 - blend

        for y in range(y0, y1):
            for x in range(x0, x1):
                if _inside(x + 0.5, y + 0.5, cx, cy, rx, ry, cos_a, sin_a):
                    before = self.current[y, x].astype(np.float32)
                    after = before * inv_blend + color.astype(np.float32) * blend
                    self.current[y, x] = np.clip(after, 0, 255).astype(np.uint8)

    def read_current(self) -> np.ndarray:
        return self.current.copy()


def _score_one(
    target: np.ndarray,
    current: np.ndarray,
    candidate: np.ndarray,
    alpha: int,
) -> tuple[float, np.ndarray]:
    height, width, _ = target.shape
    x0, y0, x1, y1 = _bounds(candidate, width, height)
    if x1 <= x0 or y1 <= y0:
        return float("inf"), np.array([0, 0, 0, 0], dtype=np.uint8)

    cx, cy, rx, ry, angle = [float(v) for v in candidate]
    cos_a = math.cos(math.radians(angle))
    sin_a = math.sin(math.radians(angle))

    total = np.zeros(3, dtype=np.float64)
    weight_sum = 0.0
    coverage = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            if _inside(x + 0.5, y + 0.5, cx, cy, rx, ry, cos_a, sin_a):
                weight = float(target[y, x, 3]) / 255.0
                total += target[y, x, :3].astype(np.float64) * weight
                weight_sum += weight
                coverage += 1

    if coverage == 0 or weight_sum < 0.5:
        return float("inf"), np.array([0, 0, 0, 0], dtype=np.uint8)

    color = np.zeros(4, dtype=np.uint8)
    color[:3] = np.clip(np.rint(total / weight_sum), 0, 255).astype(np.uint8)
    color[3] = alpha

    blend = alpha / 255.0
    inv_blend = 1.0 - blend
    delta = 0.0
    color_f = color.astype(np.float32)
    for y in range(y0, y1):
        for x in range(x0, x1):
            if _inside(x + 0.5, y + 0.5, cx, cy, rx, ry, cos_a, sin_a):
                target_px = target[y, x].astype(np.float32)
                before = current[y, x].astype(np.float32)
                after = before * inv_blend + color_f * blend
                before_error = target_px - before
                after_error = target_px - after
                delta += float(np.dot(after_error, after_error) - np.dot(before_error, before_error))

    return float(delta), color


def _bounds(candidate: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    cx, cy, rx, ry, _ = [float(v) for v in candidate]
    radius = max(rx, ry) + 2.0
    x0 = max(0, int(math.floor(cx - radius)))
    y0 = max(0, int(math.floor(cy - radius)))
    x1 = min(width, int(math.ceil(cx + radius)))
    y1 = min(height, int(math.ceil(cy + radius)))
    return x0, y0, x1, y1


def _inside(
    x: float,
    y: float,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    cos_a: float,
    sin_a: float,
) -> bool:
    dx = x - cx
    dy = y - cy
    local_x = dx * cos_a + dy * sin_a
    local_y = -dx * sin_a + dy * cos_a
    return (local_x * local_x) / (rx * rx) + (local_y * local_y) / (ry * ry) <= 1.0

