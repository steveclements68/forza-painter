from __future__ import annotations

import argparse
from pathlib import Path

from forza_gpu.config import load_profile, with_overrides
from forza_gpu.generator import generate_geometry
from forza_gpu.opencl_backend import list_opencl_devices


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Forza-compatible geometry JSON with batched GPU candidate scoring.")
    parser.add_argument("image", nargs="?", help="Image path to geometrize.")
    parser.add_argument("--profile", default="settings/c. balanced - good quality and speed.ini", help="Settings profile to load.")
    parser.add_argument("--output", help="Output JSON path.")
    parser.add_argument("--backend", choices=("opencl", "cpu"), default="opencl", help="Backend to use.")
    parser.add_argument("--allow-cpu-fallback", action="store_true", help="Use CPU reference backend if OpenCL is unavailable.")
    parser.add_argument("--device-index", type=int, help="OpenCL device index from --list-devices.")
    parser.add_argument("--list-devices", action="store_true", help="List OpenCL devices and exit.")
    parser.add_argument("--stop-at", type=int)
    parser.add_argument("--random-samples", type=int)
    parser.add_argument("--mutated-samples", type=int)
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--max-resolution", type=int)
    parser.add_argument("--posterize-levels", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-shape-fraction", type=float)
    args = parser.parse_args()

    if args.list_devices:
        for index, info in enumerate(list_opencl_devices()):
            mem_gb = info["global_mem"] / (1024 ** 3)
            print(f"{index}: {info['platform']} / {info['name']} / {info['type']} / {mem_gb:.1f} GiB")
        return 0

    if not args.image:
        parser.error("image is required unless --list-devices is used")

    config = load_profile(args.profile)
    config = with_overrides(
        config,
        stop_at=args.stop_at,
        random_samples=args.random_samples,
        mutated_samples=args.mutated_samples,
        save_every=args.save_every,
        max_resolution=args.max_resolution,
        posterize_levels=args.posterize_levels,
        seed=args.seed,
        max_shape_fraction=args.max_shape_fraction,
    )
    output = Path(args.output) if args.output else None
    generate_geometry(
        args.image,
        config,
        output_path=output,
        backend_name=args.backend,
        allow_cpu_fallback=args.allow_cpu_fallback,
        device_index=args.device_index,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

