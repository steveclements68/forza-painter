from __future__ import annotations

import numpy as np


def random_ellipses(
    rng: np.random.Generator,
    count: int,
    width: int,
    height: int,
    max_shape_fraction: float,
) -> np.ndarray:
    max_radius = max(2.0, max(width, height) * max_shape_fraction)
    centers_x = rng.uniform(0, width, count)
    centers_y = rng.uniform(0, height, count)
    radii_x = 1.0 + (rng.random(count) ** 2.0) * max_radius
    radii_y = 1.0 + (rng.random(count) ** 2.0) * max_radius
    angles = rng.uniform(0, 360.0, count)
    return np.column_stack((centers_x, centers_y, radii_x, radii_y, angles)).astype(np.float32)


def mutate_ellipses(
    rng: np.random.Generator,
    base: np.ndarray,
    count: int,
    width: int,
    height: int,
) -> np.ndarray:
    if count <= 0:
        return np.empty((0, 5), dtype=np.float32)

    candidates = np.repeat(base.reshape(1, 5), count, axis=0).astype(np.float32)
    scale = np.array(
        [
            max(2.0, width * 0.025),
            max(2.0, height * 0.025),
            max(1.0, width * 0.015),
            max(1.0, height * 0.015),
            8.0,
        ],
        dtype=np.float32,
    )
    candidates += rng.normal(0.0, scale, candidates.shape).astype(np.float32)
    candidates[:, 0] = np.clip(candidates[:, 0], 0.0, float(width - 1))
    candidates[:, 1] = np.clip(candidates[:, 1], 0.0, float(height - 1))
    candidates[:, 2] = np.clip(candidates[:, 2], 1.0, float(max(1, width)))
    candidates[:, 3] = np.clip(candidates[:, 3], 1.0, float(max(1, height)))
    candidates[:, 4] = np.mod(candidates[:, 4], 360.0)
    candidates[0] = base.astype(np.float32)
    return candidates


def candidate_to_json_data(candidate: np.ndarray) -> tuple[int, int, int, int, int]:
    x, y, rx, ry, angle = candidate.tolist()
    return (
        int(round(x)),
        int(round(y)),
        max(1, int(round(rx))),
        max(1, int(round(ry))),
        int(round(angle)) % 361,
    )

