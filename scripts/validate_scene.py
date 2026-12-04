#!/usr/bin/env python3
"""Validate the single-scene input contract used by TopoGS."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.read_write_model import read_cameras_text, read_images_text  # noqa: E402


SUPPORTED_CAMERA_MODELS = {"SIMPLE_PINHOLE", "PINHOLE", "OPENCV"}
EXPECTED_SIZE = (640, 480)


def fail(message: str, errors: list[str]) -> None:
    errors.append(message)
    print(f"[ERROR] {message}")


def camera_matrix(camera) -> np.ndarray:
    if camera.model == "SIMPLE_PINHOLE":
        fx = fy = camera.params[0]
        cx, cy = camera.params[1:3]
    else:
        fx, fy, cx, cy = camera.params[:4]
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def validate_generated(scene: Path, image_stems: set[str], errors: list[str]) -> None:
    metric_root = scene / "metric3d"
    if metric_root.exists():
        for subdir, suffix in (("depth", ".npy"), ("normal", ".png")):
            output_dir = metric_root / subdir
            missing = sorted(
                name for name in image_stems
                if not (output_dir / f"{name}{suffix}").is_file()
            )
            if missing:
                fail(
                    f"{output_dir} is missing {len(missing)} COLMAP-listed frame(s), "
                    f"e.g. {missing[0]}{suffix}",
                    errors,
                )
        if not errors:
            print(f"[OK] Metric3D outputs cover all {len(image_stems)} COLMAP-listed frames")

    plane_root = scene / "init_planes" / "sam_mask"
    if plane_root.exists():
        if not (plane_root / "all_plane_params.npy").is_file():
            fail(f"Missing {plane_root / 'all_plane_params.npy'}", errors)
        for suffix in ("_sam_label.npy", "_plane_label.npy"):
            available = list(plane_root.glob(f"*{suffix}"))
            if not available:
                fail(f"No *{suffix} files found in {plane_root}", errors)
        if not errors:
            print(f"[OK] Plane initialization outputs found in {plane_root}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--scene", type=Path, required=True, help="Prepared scene directory")
    args = parser.parse_args()

    scene = args.scene.expanduser().resolve()
    rgb_dir = scene / "iphone" / "rgb"
    intrinsic_path = scene / "iphone" / "intrinsic" / "intrinsic_depth.txt"
    cameras_path = scene / "iphone" / "colmap" / "cameras.txt"
    images_path = scene / "iphone" / "colmap" / "images.txt"
    errors: list[str] = []

    for path in (rgb_dir, intrinsic_path, cameras_path, images_path):
        if not path.exists():
            fail(f"Missing required input: {path}", errors)
    if errors:
        return 1

    try:
        cameras = read_cameras_text(str(cameras_path))
        images = read_images_text(str(images_path))
    except Exception as exc:
        fail(f"Cannot parse COLMAP text files: {exc}", errors)
        return 1

    if len(cameras) != 1:
        fail(f"Expected one shared camera in cameras.txt, found {len(cameras)}", errors)
    if not images:
        fail("images.txt contains no registered images", errors)
    if errors:
        return 1

    camera = next(iter(cameras.values()))
    if camera.model not in SUPPORTED_CAMERA_MODELS:
        fail(
            f"Unsupported camera model {camera.model}; "
            f"use one of {sorted(SUPPORTED_CAMERA_MODELS)}",
            errors,
        )
    if (camera.width, camera.height) != EXPECTED_SIZE:
        fail(f"Camera size is {(camera.width, camera.height)}, expected {EXPECTED_SIZE}", errors)

    try:
        intrinsic = np.loadtxt(intrinsic_path, dtype=float)
        if intrinsic.shape not in {(3, 3), (4, 4)}:
            fail(
                f"{intrinsic_path} must contain a 3x3 or 4x4 matrix, "
                f"found {intrinsic.shape}",
                errors,
            )
        elif not np.allclose(
            intrinsic[:3, :3], camera_matrix(camera), rtol=1e-4, atol=1e-3
        ):
            fail(
                "intrinsic_depth.txt does not match the intrinsic parameters "
                "in cameras.txt",
                errors,
            )
    except Exception as exc:
        fail(f"Cannot read {intrinsic_path}: {exc}", errors)

    listed_names = [image.name for image in images.values()]
    listed_stems = {Path(name).stem for name in listed_names}
    digitless = [name for name in listed_names if not re.search(r"\d", Path(name).stem)]
    if digitless:
        fail(
            f"Image names must contain a numeric frame index, "
            f"e.g. invalid name {digitless[0]}",
            errors,
        )

    missing = [name for name in listed_names if not (rgb_dir / name).is_file()]
    if missing:
        fail(f"{len(missing)} COLMAP-listed image(s) are missing, e.g. {missing[0]}", errors)

    wrong_size = []
    for name in listed_names:
        path = rgb_dir / name
        if not path.is_file():
            continue
        try:
            with Image.open(path) as image:
                if image.size != EXPECTED_SIZE:
                    wrong_size.append((name, image.size))
        except Exception as exc:
            fail(f"Cannot read image {path}: {exc}", errors)
    if wrong_size:
        fail(f"{len(wrong_size)} image(s) are not 640x480, e.g. {wrong_size[0]}", errors)

    rgb_count = sum(
        1
        for path in rgb_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    print(f"[INFO] RGB directory: {rgb_count} image(s)")
    print(f"[INFO] COLMAP reconstruction: {len(listed_names)} registered image(s)")
    print("[INFO] Training loader will uniformly select at most 200 views")

    validate_generated(scene, listed_stems, errors)

    if errors:
        print(f"Validation failed with {len(errors)} error(s).")
        return 1
    print("[OK] Scene is ready for TopoGS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
