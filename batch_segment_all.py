#!/usr/bin/env python3
"""Run segmenteverygrain on all local SEM and training images."""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import traceback
import urllib.request
from datetime import datetime
from pathlib import Path

import keras
import matplotlib
import numpy as np
import pandas as pd
import segment_anything

import segmenteverygrain as seg
import segmenteverygrain.interactions as si

matplotlib.use("Agg")
import matplotlib.pyplot as plt

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent
    default_results_root = repo_root / "batch_outputs"
    default_model = repo_root / "models" / "seg_model_finetuned.keras"
    default_sam = repo_root / "models" / "sam_vit_h_4b8939.pth"

    parser = argparse.ArgumentParser(
        description=(
            "Run segmenteverygrain on every image in sem_unlabeled and "
            "training_images, then save overlays, masks, summaries, and a zip."
        )
    )
    parser.add_argument(
        "--model",
        default=str(default_model),
        help="Path to the fine-tuned U-Net model.",
    )
    parser.add_argument(
        "--sam-checkpoint",
        default=str(default_sam),
        help="Path to the SAM checkpoint.",
    )
    parser.add_argument(
        "--results-root",
        default=str(default_results_root),
        help="Directory where timestamped batch result folders should be created.",
    )
    parser.add_argument(
        "--dbs-max-dist",
        type=float,
        default=60.0,
        help="Prompt spacing parameter passed to seg.label_grains.",
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=300.0,
        help="Minimum polygon area passed to seg.sam_segmentation.",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=256,
        help="Tile size for seg.predict_image.",
    )
    parser.add_argument(
        "--px-per-m",
        type=float,
        default=1.0,
        help="Pixel-to-meter conversion used for summary outputs.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip images whose output folders already contain a geojson file.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional limit for quick tests.",
    )
    parser.add_argument(
        "--zip-results",
        action="store_true",
        help="Zip the timestamped results folder when the run finishes.",
    )
    return parser.parse_args()


def ensure_sam_checkpoint(checkpoint_path: Path) -> None:
    if checkpoint_path.exists():
        return
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
    print(f"Downloading SAM checkpoint to {checkpoint_path}...")
    urllib.request.urlretrieve(url, checkpoint_path)


def collect_input_images(repo_root: Path) -> list[tuple[str, Path, str]]:
    images: list[tuple[str, Path, str]] = []

    sem_root = repo_root / "sem_unlabeled"
    if sem_root.exists():
        for path in sorted(sem_root.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                rel_parent = path.parent.relative_to(sem_root)
                images.append(("sem_unlabeled", path, str(rel_parent)))

    training_root = repo_root / "training_images"
    if training_root.exists():
        for path in sorted(training_root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if "_image" not in path.stem:
                continue
            rel_parent = path.parent.relative_to(training_root)
            images.append(("training_images", path, str(rel_parent)))

    deduped: list[tuple[str, Path, str]] = []
    seen: set[Path] = set()
    for dataset, path, rel_parent in images:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        deduped.append((dataset, path, rel_parent))
    return deduped


def normalize_stem(path: Path) -> str:
    stem = path.stem
    if stem.endswith("_image"):
        return stem[: -len("_image")]
    return stem


def normalize_coords(coords: np.ndarray | list) -> np.ndarray:
    coords_array = np.asarray(coords, dtype=float)
    if coords_array.size == 0:
        return np.empty((0, 2), dtype=float)
    return coords_array.reshape(-1, 2)


def save_prediction_preview(
    image_pred: np.ndarray, coords: np.ndarray, output_path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(image_pred)
    if len(coords) > 0:
        ax.scatter(coords[:, 0], coords[:, 1], c="k", s=8)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def save_empty_summary(summary_path: Path, histogram_path: Path) -> None:
    pd.DataFrame(columns=["message"]).to_csv(summary_path, index=False)
    save_placeholder_histogram(histogram_path, "No grains detected")


def save_placeholder_histogram(histogram_path: Path, message: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.text(0.5, 0.5, message, ha="center", va="center")
    ax.set_axis_off()
    fig.savefig(histogram_path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def save_empty_masks(mask_path: Path, mask_preview_path: Path, image: np.ndarray) -> None:
    empty_mask = np.zeros((image.shape[0], image.shape[1], 1), dtype=np.uint8)
    keras.utils.save_img(mask_path, empty_mask, scale=False)
    keras.utils.save_img(mask_preview_path, empty_mask, scale=True)


def summary_has_histogram_data(summary: pd.DataFrame) -> bool:
    if summary.empty:
        return False
    required_columns = {"major_axis_length", "minor_axis_length"}
    if not required_columns.issubset(summary.columns):
        return False
    values = summary[list(required_columns)].to_numpy(dtype=float)
    return np.isfinite(values).any()


def run_one_image(
    image_path: Path,
    output_prefix: Path,
    unet,
    sam,
    args: argparse.Namespace,
) -> dict[str, object]:
    try:
        image = si.load_image(str(image_path))
        image_pred = seg.predict_image(image, unet, I=args.tile_size)
        labels, coords = seg.label_grains(
            image,
            image_pred,
            dbs_max_dist=args.dbs_max_dist,
        )
        coords = normalize_coords(coords)

        output_prefix.parent.mkdir(parents=True, exist_ok=True)
        save_prediction_preview(
            image_pred,
            coords,
            output_prefix.with_name(output_prefix.name + "_prediction.png"),
        )

        all_grains, labels, mask_all, grain_data, fig, ax = seg.sam_segmentation(
            sam,
            image,
            image_pred,
            coords,
            labels,
            min_area=args.min_area,
            plot_image=True,
            remove_edge_grains=True,
            remove_large_objects=False,
        )

        if fig is not None:
            fig.savefig(
                output_prefix.with_name(output_prefix.name + "_grains.jpg"),
                bbox_inches="tight",
                pad_inches=0,
            )
            plt.close(fig)

        plt.imsave(
            output_prefix.with_name(output_prefix.name + "_labels.png"),
            labels,
            cmap="nipy_spectral",
        )

        grains = si.polygons_to_grains(all_grains, image=image)
        for grain in grains:
            grain.measure()

        shutil.copy2(
            image_path,
            output_prefix.with_name(output_prefix.name + image_path.suffix.lower()),
        )

        si.save_grains(
            str(output_prefix.with_name(output_prefix.name + "_grains.geojson")),
            grains,
        )
        mask_path = output_prefix.with_name(output_prefix.name + "_mask.png")
        mask_preview_path = output_prefix.with_name(output_prefix.name + "_mask2.jpg")
        if grains:
            si.save_mask(
                str(mask_path),
                grains,
                image,
                scale=False,
            )
            si.save_mask(
                str(mask_preview_path),
                grains,
                image,
                scale=True,
            )
        else:
            save_empty_masks(mask_path, mask_preview_path, image)

        summary_path = output_prefix.with_name(output_prefix.name + "_summary.csv")
        histogram_path = output_prefix.with_name(output_prefix.name + "_summary.jpg")
        if grains:
            summary = si.save_summary(str(summary_path), grains, px_per_m=args.px_per_m)
            if summary_has_histogram_data(summary):
                try:
                    si.save_histogram(str(histogram_path), summary=summary)
                except Exception:
                    save_placeholder_histogram(histogram_path, "Histogram unavailable")
            else:
                save_placeholder_histogram(histogram_path, "Histogram unavailable")
        else:
            save_empty_summary(summary_path, histogram_path)

        return {
            "prompt_count": int(len(coords)),
            "grain_count": int(len(grains)),
            "grain_data_rows": int(len(grain_data)),
            "status": "ok",
        }
    finally:
        plt.close("all")


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    model_path = Path(args.model).resolve()
    sam_checkpoint = Path(args.sam_checkpoint).resolve()
    results_root = Path(args.results_root).resolve()

    if not model_path.exists():
        print(f"Model not found: {model_path}", file=sys.stderr)
        return 1

    ensure_sam_checkpoint(sam_checkpoint)

    print(f"Loading U-Net model from {model_path}...")
    unet = keras.saving.load_model(
        model_path,
        custom_objects={"weighted_crossentropy": seg.weighted_crossentropy},
    )

    print(f"Loading SAM model from {sam_checkpoint}...")
    sam = segment_anything.sam_model_registry["default"](checkpoint=str(sam_checkpoint))

    images = collect_input_images(repo_root)
    if args.max_images is not None:
        images = images[: args.max_images]

    if not images:
        print("No input images found.", file=sys.stderr)
        return 1

    run_dir = results_root / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.csv"
    readme_path = run_dir / "README.txt"
    readme_path.write_text(
        "\n".join(
            [
                "Batch segmentation results",
                "",
                "Files saved for each image:",
                "- *_prediction.png : U-Net prediction with SAM prompt locations",
                "- *_grains.jpg : segmented grain overlay",
                "- *_labels.png : labeled grain map",
                "- *_grains.geojson : grain polygons",
                "- *_summary.csv : grain measurements",
                "- *_summary.jpg : histogram summary",
                "- *_mask.png : machine-readable mask",
                "- *_mask2.jpg : human-readable mask",
                "- *.<ext> : copy of the original input image",
            ]
        )
    )

    manifest_rows: list[dict[str, object]] = []
    total = len(images)
    print(f"Found {total} images to process.")

    for index, (dataset, image_path, rel_parent) in enumerate(images, start=1):
        image_name = normalize_stem(image_path)
        output_dir = run_dir / dataset / rel_parent / image_name
        output_prefix = output_dir / image_name
        geojson_path = output_prefix.with_name(output_prefix.name + "_grains.geojson")
        print(f"[{index}/{total}] {image_path}")

        if args.skip_existing and geojson_path.exists():
            manifest_rows.append(
                {
                    "dataset": dataset,
                    "image_path": str(image_path),
                    "output_dir": str(output_dir),
                    "status": "skipped_existing",
                    "prompt_count": "",
                    "grain_count": "",
                    "grain_data_rows": "",
                    "error": "",
                }
            )
            continue

        try:
            result = run_one_image(image_path, output_prefix, unet, sam, args)
            manifest_rows.append(
                {
                    "dataset": dataset,
                    "image_path": str(image_path),
                    "output_dir": str(output_dir),
                    "status": result["status"],
                    "prompt_count": result["prompt_count"],
                    "grain_count": result["grain_count"],
                    "grain_data_rows": result["grain_data_rows"],
                    "error": "",
                }
            )
        except Exception as exc:  # pragma: no cover - logging path
            traceback.print_exc()
            manifest_rows.append(
                {
                    "dataset": dataset,
                    "image_path": str(image_path),
                    "output_dir": str(output_dir),
                    "status": "error",
                    "prompt_count": "",
                    "grain_count": "",
                    "grain_data_rows": "",
                    "error": str(exc),
                }
            )

        with manifest_path.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "dataset",
                    "image_path",
                    "output_dir",
                    "status",
                    "prompt_count",
                    "grain_count",
                    "grain_data_rows",
                    "error",
                ],
            )
            writer.writeheader()
            writer.writerows(manifest_rows)

    if args.zip_results:
        archive_path = shutil.make_archive(str(run_dir), "zip", run_dir.parent, run_dir.name)
        print(f"Created zip archive: {archive_path}")

    print(f"Results saved in: {run_dir}")
    print(f"Manifest saved in: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
