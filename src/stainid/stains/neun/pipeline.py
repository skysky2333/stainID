from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from stainid.stains.neun.cellpose import classify_cellpose_masks
from stainid.stains.neun.classifier import build_matrix_from_contexts, object_contexts
from stainid.stains.neun.profiles import combine_profile_and_cellpose_reviews, review_table_rows, segment_dab_profiles
from stainid.tables import format_csv_value

Image.MAX_IMAGE_PIXELS = None


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def neun_candidates(
    rgb: np.ndarray,
    raw_masks: np.ndarray,
    threshold: float,
    pixel_width_um: float,
    pixel_height_um: float,
    manual_mask: np.ndarray,
    tile_id: str,
) -> tuple[list[dict[str, object]], np.ndarray, np.ndarray]:
    """All NeuN candidate profiles in a field (stain contours + Cellpose cells) and their label images."""
    _, cellpose_objects, cellpose_labels = classify_cellpose_masks(
        raw_masks, rgb, threshold, pixel_width_um, pixel_height_um
    )
    cellpose_objects = [
        {
            **{
                key: str(format_csv_value(value))
                for key, value in row.items()
                if key != "label"
            },
            "label": label,
        }
        for label, row in enumerate(cellpose_objects, start=1)
    ]
    profile_objects, profile_labels = segment_dab_profiles(
        rgb, threshold, pixel_width_um, pixel_height_um, manual_mask
    )
    combined = combine_profile_and_cellpose_reviews(
        threshold,
        profile_objects,
        profile_labels,
        cellpose_labels,
        cellpose_objects,
        manual_mask,
    )
    rows = [
        {
            **row,
            "selection_area_um2": row["profile_area_um2"]
            if row["source_kind"] == "dab_profile"
            else row["area_um2"],
        }
        for row in review_table_rows(combined, tile_id)
    ]
    return rows, profile_labels, cellpose_labels


def neun_feature_matrix(rgb: np.ndarray, rows: list[dict[str, object]], pixel_size_um: float, context_um: float = 55.0) -> tuple[np.ndarray, list[str]]:
    contexts = object_contexts(rgb[:, :, ::-1], rows, pixel_size_um, context_um)
    return build_matrix_from_contexts(rows, contexts)


__all__ = ["neun_candidates", "neun_feature_matrix"]
