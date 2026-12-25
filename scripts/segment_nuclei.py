"""Run StarDist on a QuPath tile export without starting SAM or CTG-PAM."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.segmentation import find_boundaries
from stardist.models import StarDist2D

from detector import cell_detector_from_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tile_dir", type=Path, help="QuPath export directory containing tiles.csv")
    parser.add_argument("output_dir", type=Path, help="Directory for masks and nucleus_counts.csv")
    parser.add_argument("--overlay", nargs="+", default=[], help="Tile IDs to save as preview images")
    parser.add_argument("--resume", action="store_true", help="Reuse masks from an interrupted run")
    args = parser.parse_args()

    with (args.tile_dir / "tiles.csv").open(encoding="utf-8-sig", newline="") as file:
        tiles = list(csv.DictReader(file))
    if not tiles:
        parser.error("tiles.csv has no tiles.")
    tile_ids = {tile["tile"] for tile in tiles}
    if not set(args.overlay).issubset(tile_ids):
        parser.error("Each requested overlay tile must appear in tiles.csv.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.resume:
        parser.error("Output directory is not empty. Use a new directory or --resume.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cache = Path.home() / ".keras" / "models" / "StarDist2D"
    model = StarDist2D(None, name="2D_versatile_he", basedir=cache)
    print(f"Segmenting {len(tiles)} tiles with StarDist", flush=True)
    counts = []
    for index, tile in enumerate(tiles, start=1):
        tile_id = tile["tile"]
        tile_output = args.output_dir / tile_id
        tile_output.mkdir(exist_ok=True)
        mask_path = tile_output / "cell_map.npy"
        expected_shape = int(tile["height_px"]), int(tile["width_px"])
        source = args.tile_dir / tile_id / "img.png"
        if args.resume and mask_path.exists():
            labels = np.load(mask_path, allow_pickle=False)
            if labels.shape != expected_shape:
                raise ValueError(f"Saved mask size does not match tiles.csv: {mask_path}")
        else:
            with Image.open(source) as image:
                rgb = np.asarray(image.convert("RGB"))
            if rgb.shape[:2] != expected_shape:
                raise ValueError(f"Image size does not match tiles.csv: {source}")
            labels = cell_detector_from_model(rgb, model)
            dtype = np.uint16 if labels.max() <= np.iinfo(np.uint16).max else np.uint32
            temporary = mask_path.with_suffix(".npy.tmp")
            with temporary.open("wb") as file:
                np.save(file, labels.astype(dtype))
            temporary.replace(mask_path)

        if tile_id in args.overlay:
            with Image.open(source) as image:
                preview = np.array(image.convert("RGB"))
            preview[find_boundaries(labels, mode="inner")] = (0, 255, 255)
            Image.fromarray(preview).save(tile_output / "nuclei_overlay.png")
        count = np.count_nonzero(np.unique(labels))
        counts.append({**tile, "detected_nuclei": count})
        if index == 1 or index % 10 == 0 or index == len(tiles):
            print(f"{index}/{len(tiles)}  {tile_id}: {count} nuclei", flush=True)

    summary = args.output_dir / "nucleus_counts.csv"
    with summary.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(counts[0]))
        writer.writeheader()
        writer.writerows(counts)
    print(f"Saved per-tile counts to {summary}", flush=True)


if __name__ == "__main__":
    main()
