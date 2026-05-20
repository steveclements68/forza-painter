from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ShapeRecord:
    x: int
    y: int
    w: int
    h: int
    rotation: int
    color: tuple[int, int, int, int]
    score: float


def make_records(
    width: int,
    height: int,
    background: tuple[int, int, int, int],
    shapes: list[ShapeRecord],
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = [
        {
            "type": 1,
            "data": [0, 0, int(width), int(height)],
            "color": [int(channel) for channel in background],
            "score": 0,
        }
    ]

    for shape in shapes:
        records.append(
            {
                "type": 16,
                "data": [
                    int(shape.x),
                    int(shape.y),
                    int(shape.w),
                    int(shape.h),
                    int(shape.rotation),
                ],
                "color": [int(channel) for channel in shape.color],
                "score": round(float(shape.score), 6),
            }
        )
    return records


def write_json(
    path: str | Path,
    width: int,
    height: int,
    background: tuple[int, int, int, int],
    shapes: list[ShapeRecord],
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    records = make_records(width, height, background, shapes)
    output.write_text(json.dumps(records, separators=(",", ":")) + "\n", encoding="utf-8")
    return output

