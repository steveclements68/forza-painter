from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class GeometrizeConfig:
    max_preview_size: int = 500
    max_resolution: int = 1200
    max_threads: int = 0
    mutated_samples: int = 500
    posterize_levels: int = 256
    preview_every: int = 3
    random_samples: int = 5000
    redundant_check_every: int = 1000
    save_at: tuple[int, ...] = (500, 1000, 1500, 2000, 2500, 3000)
    save_every: int = 10
    stop_at: int = 3000
    alpha: int = 255
    seed: int = 9001
    mutation_rounds: int = 1
    max_shape_fraction: float = 0.12


_KEYS = {field.name for field in GeometrizeConfig.__dataclass_fields__.values()}


def _parse_value(key: str, value: str):
    value = value.strip()
    if key == "save_at":
        return tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if key == "max_shape_fraction":
        return float(value)
    if key in _KEYS:
        return int(value)
    return value


def load_profile(path: str | Path | None) -> GeometrizeConfig:
    config = GeometrizeConfig()
    if path is None:
        return config

    values: dict[str, object] = {}
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = [part.strip() for part in line.split("=", 1)]
        key = _to_snake_case(key)
        if key in _KEYS:
            values[key] = _parse_value(key, value)
    return replace(config, **values)


def with_overrides(config: GeometrizeConfig, **overrides: object) -> GeometrizeConfig:
    cleaned = {key: value for key, value in overrides.items() if value is not None}
    return replace(config, **cleaned)


def _to_snake_case(key: str) -> str:
    chars: list[str] = []
    for char in key:
        if char.isupper() and chars:
            chars.append("_")
        chars.append(char.lower())
    return "".join(chars)

