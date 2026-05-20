from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

from .candidates import candidate_to_json_data, mutate_ellipses, random_ellipses
from .config import GeometrizeConfig
from .cpu_backend import CpuBackend
from .json_output import ShapeRecord, write_json
from .opencl_backend import OpenClBackend


def generate_geometry(
    image_path: str | Path,
    config: GeometrizeConfig,
    output_path: str | Path | None = None,
    backend_name: str = "opencl",
    allow_cpu_fallback: bool = False,
    device_index: int | None = None,
) -> Path:
    source = Path(image_path)
    target = _load_target(source, config.max_resolution, config.posterize_levels)
    height, width, _ = target.shape
    background = _background_color(target)
    initial = np.zeros_like(target, dtype=np.uint8)
    initial[:, :, 0] = background[0]
    initial[:, :, 1] = background[1]
    initial[:, :, 2] = background[2]
    initial[:, :, 3] = background[3]

    backend = _create_backend(backend_name, target, initial, config, allow_cpu_fallback, device_index)
    rng = np.random.default_rng(config.seed)
    shapes: list[ShapeRecord] = []
    output = Path(output_path) if output_path else _default_output_path(source)
    last_save = time.perf_counter()

    print(f"Using backend: {backend.name}")
    if hasattr(backend, "device_info"):
        info = backend.device_info
        print(f"OpenCL device: {info['platform']} / {info['name']}")
    print(f"Target size: {width}x{height}; stopAt={config.stop_at}; randomSamples={config.random_samples}; mutatedSamples={config.mutated_samples}")

    failed_rounds = 0
    for index in range(1, config.stop_at + 1):
        candidates = random_ellipses(rng, config.random_samples, width, height, config.max_shape_fraction)
        best_candidate, best_color, best_score = _best_from_batch(backend, candidates)

        for _ in range(max(0, config.mutation_rounds)):
            mutants = mutate_ellipses(rng, best_candidate, config.mutated_samples, width, height)
            if len(mutants) == 0:
                break
            mutated_candidate, mutated_color, mutated_score = _best_from_batch(backend, mutants)
            if mutated_score < best_score:
                best_candidate, best_color, best_score = mutated_candidate, mutated_color, mutated_score

        if not np.isfinite(best_score) or best_score >= -0.5:
            failed_rounds += 1
            print(f"Shape {index}: no improving candidate found ({failed_rounds}/20)")
            if failed_rounds >= 20:
                break
            continue
        failed_rounds = 0

        backend.apply_shape(best_candidate, best_color)
        x, y, w, h, rotation = candidate_to_json_data(best_candidate)
        improvement = _normalized_improvement(best_score, width, height)
        shapes.append(
            ShapeRecord(
                x=x,
                y=y,
                w=w,
                h=h,
                rotation=rotation,
                color=tuple(int(channel) for channel in best_color.tolist()),
                score=improvement,
            )
        )

        should_save = index in config.save_at or (config.save_every > 0 and index % config.save_every == 0)
        if should_save:
            checkpoint = _checkpoint_path(output, index) if index in config.save_at else output
            write_json(checkpoint, width, height, background, shapes)
            elapsed = time.perf_counter() - last_save
            print(f"Shape {index}: saved {checkpoint} improvement={improvement:.6f} dt={elapsed:.2f}s")
            last_save = time.perf_counter()

    final_path = write_json(output, width, height, background, shapes)
    print(f"Wrote {len(shapes)} shapes to {final_path}")
    return final_path


def _create_backend(
    backend_name: str,
    target: np.ndarray,
    initial: np.ndarray,
    config: GeometrizeConfig,
    allow_cpu_fallback: bool,
    device_index: int | None,
):
    if backend_name == "cpu":
        return CpuBackend(target, initial, alpha=config.alpha)
    try:
        return OpenClBackend(target, initial, alpha=config.alpha, device_index=device_index)
    except Exception:
        if not allow_cpu_fallback:
            raise
        print("OpenCL backend unavailable; falling back to CPU reference backend.")
        return CpuBackend(target, initial, alpha=config.alpha)


def _best_from_batch(backend, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    scores, colors = backend.score_candidates(candidates)
    best_index = int(np.argmin(scores))
    return candidates[best_index].copy(), colors[best_index].copy(), float(scores[best_index])


def _load_target(path: Path, max_resolution: int, posterize_levels: int) -> np.ndarray:
    image = Image.open(path).convert("RGBA")
    width, height = image.size
    max_side = max(width, height)
    if max_resolution > 0 and max_side > max_resolution:
        scale = max_resolution / max_side
        next_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        image = image.resize(next_size, Image.Resampling.LANCZOS)
    target = np.asarray(image, dtype=np.uint8).copy()
    if 1 < posterize_levels < 256:
        scale = 255.0 / float(posterize_levels - 1)
        target = np.rint(np.rint(target.astype(np.float32) / scale) * scale).clip(0, 255).astype(np.uint8)
    return np.ascontiguousarray(target)


def _background_color(target: np.ndarray) -> tuple[int, int, int, int]:
    alpha = target[:, :, 3].astype(np.float32)
    if np.all(alpha >= 255):
        rgb = np.rint(target[:, :, :3].reshape(-1, 3).mean(axis=0)).astype(np.uint8)
        return int(rgb[0]), int(rgb[1]), int(rgb[2]), 255
    return 255, 0, 255, 0


def _default_output_path(source: Path) -> Path:
    folder = source.with_suffix("")
    return folder / f"{source.stem}.gpu.json"


def _checkpoint_path(output: Path, shape_count: int) -> Path:
    return output.with_name(f"{output.stem}.{shape_count}{output.suffix}")


def _normalized_improvement(delta: float, width: int, height: int) -> float:
    denom = max(1.0, float(width * height * 4 * 255 * 255))
    return max(0.0, -float(delta) / denom)

