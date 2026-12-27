"""Classify StarDist nuclei on QuPath tiles using the pretrained CCG classifier."""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np
from matplotlib.image import imread
from PIL import Image
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries
import torch

from cell_tissue_graph import cells_dataset
from detector import tissue_detector_from_model
from model import CellMLP, LightGCN
from utils import location_to_dist


CELL_FIELDS = (
    "tile", "nucleus_id", "x_level0", "y_level0", "area_px2", "lymphocyte_score",
    "predicted_lymphocyte", "available_ccg_nodes", "tile_qc",
)
MAX_CCG_NODES = 20
MAX_CTG_REGIONS = 2
SAM_POINTS_PER_SIDE = 32
SAM_POINTS_PER_BATCH = 16


@dataclass
class Tile:
    name: str
    x: int
    y: int
    mask: np.ndarray
    cells: dict = field(default_factory=dict)

    @property
    def right(self):
        return self.x + self.mask.shape[1]

    @property
    def bottom(self):
        return self.y + self.mask.shape[0]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def cell_graph_features(features, centers, areas):
    """Match the published CCG implementation, allowing fewer than 20 nodes."""
    radii = np.sqrt(areas) / np.pi
    dist = np.maximum(location_to_dist(centers, centers) - radii[:, None] - radii[None, :], 0)
    # Guarantee that the target nucleus comes first when distances are tied at zero.
    order_dist = dist.copy()
    np.fill_diagonal(order_dist, -1)
    node_count = min(MAX_CCG_NODES, len(features))
    candidates = np.argsort(order_dist, axis=1)[:, :node_count]
    graph = LightGCN(K=3)
    adjusted = np.empty_like(features)
    for i, nodes in enumerate(candidates):
        adjacency = (dist[np.ix_(nodes, nodes)] < 50).astype(float)
        np.fill_diagonal(adjacency, 0)
        degrees = np.diag(adjacency.sum(axis=1))
        adjusted[i] = graph.compute(adjacency, degrees, features[nodes])[0]
    return adjusted


def tissue_graph_features(features, centers, areas, tissue_features, tissue_centers, tissue_areas):
    """Use the same CTG adjacency as the original, with zero to two tissue edges."""
    graph = LightGCN(K=3)
    adjusted = graph.alpha * features
    edge_counts = np.zeros(len(features), dtype=int)
    if len(tissue_features) == 0:
        return adjusted, edge_counts
    distances = location_to_dist(centers, tissue_centers)
    distances -= np.sqrt(areas)[:, None] / np.pi
    distances -= np.sqrt(tissue_areas)[None, :] / np.pi
    for i, candidates in enumerate(np.argsort(distances, axis=1)[:, :MAX_CTG_REGIONS]):
        connected = candidates[distances[i, candidates] < 5]
        edge_counts[i] = len(connected)
        if not len(connected):
            continue
        adjacency = np.zeros((1 + len(connected), 1 + len(connected)))
        adjacency[0, 1:] = adjacency[1:, 0] = 1
        degrees = np.diag(adjacency.sum(axis=1))
        node_features = np.vstack((features[i], tissue_features[connected]))
        adjusted[i] = graph.compute(adjacency, degrees, node_features)[0]
    return adjusted, edge_counts


@torch.inference_mode()
def classify_tile(tile, mask_path, dataset, model, device, qc, *, tissue_mask_path=None):
    regions = regionprops(np.asarray(tile.mask, dtype=np.int32))
    if not regions:
        return 0
    centers = np.array([region.centroid for region in regions])
    areas = np.array([region.area for region in regions])
    features = dataset.node_feature_slice(tile.name, mask_path=mask_path)
    adjusted = cell_graph_features(features, centers, areas)
    feature_blocks = [features, adjusted]
    tissue_count = 0
    if tissue_mask_path is not None:
        tissue_mask = np.load(tissue_mask_path, allow_pickle=False)
        if tissue_mask.shape != tile.mask.shape:
            raise ValueError(f"Tissue mask size does not match the nucleus mask: {tissue_mask_path}")
        tissue_regions = regionprops(tissue_mask.astype(np.int32, copy=False))
        tissue_count = len(tissue_regions)
        tissue_features = dataset.node_feature_slice(tile.name, is_cell=False, mask_path=tissue_mask_path)
        context, tissue_edges = tissue_graph_features(
            features, centers, areas, tissue_features,
            np.array([region.centroid for region in tissue_regions]),
            np.array([region.area for region in tissue_regions]),
        )
        feature_blocks.append(context)
    inputs = torch.as_tensor(np.hstack(feature_blocks), dtype=torch.float32, device=device)
    scores = model(inputs).softmax(1).cpu().numpy()
    for i, (region, (y, x), score) in enumerate(zip(regions, centers, scores, strict=True)):
        tile.cells[region.label] = {
            "tile": tile.name,
            "nucleus_id": region.label,
            "x_level0": tile.x + x,
            "y_level0": tile.y + y,
            "area_px2": int(region.area),
            "lymphocyte_score": float(score[0]),
            "predicted_lymphocyte": int(score.argmax() == 0),
            "available_ccg_nodes": min(MAX_CCG_NODES, len(regions)),
            "tile_qc": qc,
        }
        if tissue_mask_path is not None:
            tile.cells[region.label]["sam_regions"] = tissue_count
            tile.cells[region.label]["ctg_tissue_edges"] = int(tissue_edges[i])
    return tissue_count


def overlapping_matches(a, b):
    """Match nuclei only where their instance masks overlap in WSI coordinates."""
    x0, y0 = max(a.x, b.x), max(a.y, b.y)
    x1, y1 = min(a.right, b.right), min(a.bottom, b.bottom)
    if x0 >= x1 or y0 >= y1:
        return []
    aa = a.mask[y0-a.y:y1-a.y, x0-a.x:x1-a.x]
    bb = b.mask[y0-b.y:y1-b.y, x0-b.x:x1-b.x]
    both = (aa != 0) & (bb != 0)
    pairs = (aa[both].astype(np.uint64) << 32) | bb[both].astype(np.uint64)
    keys, overlaps = np.unique(pairs, return_counts=True)
    best_a, best_b = {}, {}
    for packed, overlap in zip(keys, overlaps):
        a_id, b_id = int(packed) >> 32, int(packed) & 0xFFFFFFFF
        smaller = min(a.cells[a_id]["area_px2"], b.cells[b_id]["area_px2"])
        fraction = overlap / smaller
        if fraction < 0.60:
            continue
        match = (int(overlap), fraction, a_id, b_id)
        best_a[a_id] = max(match, best_a.get(a_id, match))
        best_b[b_id] = max(match, best_b.get(b_id, match))
    return [match for match in best_a.values() if best_b[match[3]] == match]


def merge_tiles(tiles):
    tiles_by_name = {tile.name: tile for tile in tiles}
    by_key = {(tile.name, label): cell for tile in tiles for label, cell in tile.cells.items()}
    parent = {key: key for key in by_key}
    group_tiles = {key: {key[0]} for key in by_key}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    matches = []
    nonempty = [tile for tile in tiles if tile.cells]
    for a, b in combinations(nonempty, 2):
        for overlap, fraction, a_id, b_id in overlapping_matches(a, b):
            matches.append((fraction, overlap, (a.name, a_id), (b.name, b_id)))
    for _, _, a_key, b_key in sorted(matches, reverse=True):
        ra, rb = root(a_key), root(b_key)
        # Two separate detections from the same tile cannot represent one group.
        if ra != rb and group_tiles[ra].isdisjoint(group_tiles[rb]):
            parent[rb] = ra
            group_tiles[ra].update(group_tiles.pop(rb))

    groups = defaultdict(list)
    for key, cell in by_key.items():
        groups[root(key)].append(cell)

    def representative_rank(cell):
        tile = tiles_by_name[cell["tile"]]
        x, y = cell["x_level0"], cell["y_level0"]
        edge_margin = min(x - tile.x, tile.right - x, y - tile.y, tile.bottom - y)
        return (cell["available_ccg_nodes"] == MAX_CCG_NODES, edge_margin, cell["area_px2"])

    unique = []
    for members in groups.values():
        chosen = max(members, key=representative_rank)
        disagreement = len({cell["predicted_lymphocyte"] for cell in members}) > 1
        review = (
            disagreement
            or chosen["available_ccg_nodes"] < MAX_CCG_NODES
            or chosen["tile_qc"] == "review_blank"
            or chosen.get("sam_regions") == 0
        )
        unique.append({
            **chosen, "overlap_detections": len(members),
            "overlap_class_disagreement": int(disagreement), "review": int(review),
        })
    return unique


def save_overlay(path, source, tile):
    with Image.open(source) as image:
        rgb = np.array(image.convert("RGB"))
    edge = find_boundaries(tile.mask, mode="inner") & (tile.mask != 0)
    colors = np.zeros(int(tile.mask.max()) + 1, dtype=bool)
    for label, cell in tile.cells.items():
        colors[label] = bool(cell["predicted_lymphocyte"])
    lymph = colors[tile.mask]
    rgb[edge & lymph] = (255, 0, 0)
    rgb[edge & ~lymph] = (0, 185, 255)
    Image.fromarray(rgb).save(path)


def main(*, use_ctg=False):
    method = "ctg" if use_ctg else "ccg"
    parser = argparse.ArgumentParser(description=f"Classify StarDist nuclei with pretrained {method.upper()}.")
    parser.add_argument("tile_dir", type=Path, help="QuPath export with tiles.csv and img.png files")
    parser.add_argument("nuclei_dir", type=Path, help="StarDist output with cell_map.npy files")
    parser.add_argument("output_dir", type=Path, help="New directory for classifications and counts")
    default_weights = "models/ctg_pam.pth" if use_ctg else "models/ccg.pth"
    parser.add_argument("--weights", type=Path, default=Path(default_weights))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--overlay", nargs="+", default=[], help="Tile IDs to save as example overlays")
    if use_ctg:
        parser.add_argument("--sam-checkpoint", type=Path, default=Path("models/sam_vit_h_4b8939.pth"))
        parser.add_argument("--sam-device", default="cuda:0")
        parser.add_argument("--resume", action="store_true", help="Reuse saved SAM masks from this run")
    args = parser.parse_args()

    rows = read_csv(args.tile_dir / "tiles.csv")
    names = {row["tile"] for row in rows}
    if not rows or len(names) != len(rows):
        parser.error("tiles.csv must contain one row per unique tile.")
    if len({(row["z"], row["t"], row["downsample"]) for row in rows}) != 1 or any(
        float(row["downsample"]) != 1 for row in rows
    ):
        parser.error("Use one image plane exported at downsample 1.")
    if not set(args.overlay).issubset(names):
        parser.error("Each overlay tile must appear in tiles.csv.")
    qc_path = args.tile_dir / "tiles_qc.csv"
    qc = {row["tile"]: row["qc_group"] for row in read_csv(qc_path)} if qc_path.exists() else {}
    sam_generator = None
    if use_ctg:
        run_config = {key: str(getattr(args, key).resolve()) for key in
                      ("tile_dir", "nuclei_dir", "weights", "sam_checkpoint")}
        config_path = args.output_dir / "run_inputs.json"
        if args.resume:
            if not config_path.is_file() or json.loads(config_path.read_text(encoding="utf-8")) != run_config:
                parser.error("--resume requires an output directory with matching input paths.")
        else:
            args.output_dir.mkdir(parents=True, exist_ok=False)
            config_path.write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
        tissue_dir = args.output_dir / "tissue_masks"
        tissue_dir.mkdir(exist_ok=True)
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)

    dataset = cells_dataset(args.tile_dir, ifdetector=False)
    device = torch.device(args.device)
    model = CellMLP(50, 24 if use_ctg else 16).to(device)
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.eval()
    tiles, tile_counts = [], []
    for index, row in enumerate(rows, start=1):
        name = row["tile"]
        mask_path = args.nuclei_dir / name / "cell_map.npy"
        mask = np.load(mask_path, mmap_mode="r", allow_pickle=False)
        if mask.shape != (int(row["height_px"]), int(row["width_px"])):
            raise ValueError(f"Nucleus mask size does not match tiles.csv: {mask_path}")
        tile = Tile(name, int(row["x_level0"]), int(row["y_level0"]), mask)
        source = args.tile_dir / name / "img.png"
        tissue_path = None
        if use_ctg and mask.any():
            tissue_path = tissue_dir / f"{name}.npy"
            if not tissue_path.exists():
                if sam_generator is None:
                    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

                    sam = sam_model_registry["vit_h"](checkpoint=str(args.sam_checkpoint)).to(args.sam_device)
                    sam_generator = SamAutomaticMaskGenerator(
                        sam, points_per_side=SAM_POINTS_PER_SIDE, points_per_batch=SAM_POINTS_PER_BATCH,
                    )
                tissues = tissue_detector_from_model(imread(source), sam_generator)
                temporary = tissue_path.with_suffix(".npy.tmp")
                with temporary.open("wb") as file:
                    np.save(file, tissues.astype(np.int32))
                temporary.replace(tissue_path)
        tissue_count = classify_tile(tile, mask_path, dataset, model, device, qc.get(name, ""),
                                     tissue_mask_path=tissue_path)
        tiles.append(tile)
        tile_counts.append({
            **row, "nuclei": len(tile.cells),
            "predicted_lymphocytes": sum(cell["predicted_lymphocyte"] for cell in tile.cells.values()),
            "status": "empty" if not tile.cells else "sparse" if len(tile.cells) < MAX_CCG_NODES else "classified",
        })
        if use_ctg:
            tile_counts[-1]["sam_regions"] = tissue_count
            tile_counts[-1]["nuclei_with_tissue_edges"] = sum(
                cell["ctg_tissue_edges"] > 0 for cell in tile.cells.values()
            )
        if name in args.overlay:
            save_overlay(args.output_dir / f"{name}_{method}_overlay.png", source, tile)
        if index % 10 == 0 or index == len(rows):
            print(f"Classified {index}/{len(rows)} tiles", flush=True)

    raw_cells = [cell for tile in tiles for cell in tile.cells.values()]
    print("Matching duplicate detections in tile overlaps", flush=True)
    unique_cells = merge_tiles(tiles)
    write_csv(args.output_dir / "tile_summary.csv", tile_counts, tuple(tile_counts[0]))
    cell_fields = (*CELL_FIELDS, "sam_regions", "ctg_tissue_edges") if use_ctg else CELL_FIELDS
    write_csv(args.output_dir / "tile_cells.csv", raw_cells, cell_fields)
    write_csv(args.output_dir / "cells_deduplicated.csv", unique_cells,
              (*cell_fields, "overlap_detections", "overlap_class_disagreement", "review"))
    summary = {
        "tiles": len(tiles),
        "empty_tiles": sum(row["status"] == "empty" for row in tile_counts),
        "sparse_tiles": sum(row["status"] == "sparse" for row in tile_counts),
        "raw_nucleus_detections": len(raw_cells),
        "deduplicated_nuclei": len(unique_cells),
        "deduplicated_predicted_lymphocytes": sum(cell["predicted_lymphocyte"] for cell in unique_cells),
        "nuclei_flagged_for_review": sum(cell["review"] for cell in unique_cells),
        "overlap_class_disagreements": sum(cell["overlap_class_disagreement"] for cell in unique_cells),
    }
    if use_ctg:
        summary["sam_processed_tiles"] = sum(row["nuclei"] > 0 for row in tile_counts)
        summary["nonempty_tiles_without_sam_regions"] = sum(
            row["nuclei"] > 0 and row["sam_regions"] == 0 for row in tile_counts
        )
        summary["deduplicated_nuclei_with_tissue_edges"] = sum(
            cell["ctg_tissue_edges"] > 0 for cell in unique_cells
        )
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
