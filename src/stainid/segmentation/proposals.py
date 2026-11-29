"""The candidates of the segmentation check's fields, and what the detection did with them.

The candidates are the v2 detection's (the candidate store, `labels.candidate_store`): every candidate whose centre
lies in the field's picture (its square and the margin), each drawn from its outline (the store's default,
`candidate_store.ai_outline`) into the first label image it does not overlap. They are a result of the check, not a
picture for viewing: `<tables>/segmentation_benchmark/proposals/<stain>/<field>.npz` holds the label images (`layers`)
and, per candidate, its key into them (`layer`, `label`), its centre (`x`, `y`, field pixels) and its id (`source`),
with the store table, the stain threshold and `VERSION` it was made with (made again when any of them changes).

Which candidates the detection counted (accepted) is decided when scoring, from the store as it is then
(`detections`), and so are the counted objects' outlines (`outlines`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from stainid.project import Project
from stainid.tables import save_npz_atomic

VERSION = 2  # 2: the v2 detection's candidates (1 was a segmentation of the check's own, with the first detection's calls)
MATCH_PX = 4.0  # a counted object is the candidate whose centre lies this close


def crop_origin(tile: dict, context_px: int) -> tuple[int, int]:
    """Where a field's picture (its square and margin) starts in the core image, as the detection step cuts it."""
    return max(0, int(tile["x_px"]) - context_px), max(0, int(tile["y_px"]) - context_px)


def folder(project: Project) -> Path:
    return project.output("tables") / "segmentation_benchmark"


def path(project: Project, stain: str, tile_id: str) -> Path:
    return folder(project) / "proposals" / stain / f"{tile_id}.npz"


def _threshold(loader, tile: dict) -> float:
    return float(loader.calibration[(tile["tma"], tile["stain"])])


def _store_stamp(project: Project, tile: dict) -> str:
    """The store table of the field's core image, as when it was last written ("" before the v2 detection)."""
    from stainid import candidates as store  # noqa: PLC0415

    try:
        stat = store.path(project, tile["stain"], str(tile["core_id"])).stat()
    except FileNotFoundError:
        return ""
    return f"{stat.st_mtime_ns}:{stat.st_size}"


def current(project: Project, tile: dict, loader) -> bool:
    """Whether the field's saved candidates were made with this version, the slide's current stain threshold and the
    store table as it is now."""
    target = path(project, tile["stain"], tile["tile_id"])
    if not target.exists():
        return False
    with np.load(target) as saved:
        return (int(saved["version"]) == VERSION and np.isclose(float(saved["threshold"]), _threshold(loader, tile))
                and "store" in saved.files and str(saved["store"]) == _store_stamp(project, tile))


def _in_picture(project: Project, tile: dict) -> pd.DataFrame:
    """The v2 candidates whose centre lies in the field's picture, in its pixels (`candidate_store.in_field`)."""
    from stainid.labels import candidate_store  # noqa: PLC0415

    if str(tile["core_id"]) not in candidate_store.cores(project, tile["stain"]):
        return pd.DataFrame()
    return candidate_store.in_field(project, tile["stain"], tile, project.context_px)


def _draw(points, shape: tuple[int, int]) -> np.ndarray | None:
    import cv2  # noqa: PLC0415

    if not points or len(points) < 3:
        return None
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(np.asarray(points, float)).astype(np.int32)], 1)
    return mask.astype(bool) if mask.any() else None


def compute(project: Project, tile: dict, loader) -> int:
    """Save every v2 candidate of one field's picture (with its margin), each drawn from its outline into the first
    label image it does not overlap; returns how many."""
    from stainid.labels import candidate_store  # noqa: PLC0415

    field = loader.load(tile)
    shape = field.rgb.shape[:2]
    found = _in_picture(project, tile)
    layers: list[np.ndarray] = []
    rows: list[tuple[int, int, float, float, str]] = []
    for _, row in found.iterrows() if len(found) else []:
        mask = _draw(candidate_store.ai_outline(row), shape)
        if mask is None:
            continue
        layer = next((i for i, image in enumerate(layers) if not image[mask].any()), None)
        if layer is None:
            layers.append(np.zeros(shape, np.uint32))
            layer = len(layers) - 1
        label = int(layers[layer].max()) + 1
        layers[layer][mask] = label
        rows.append((layer, label, float(row.x), float(row.y), str(row.candidate_id)))
    stack = np.stack(layers) if layers else np.zeros((1, *shape), np.uint32)
    if stack.max(initial=0) < 65536:
        stack = stack.astype(np.uint16)
    inner = np.array([field.inner[0].start, field.inner[1].start, field.inner[0].stop, field.inner[1].stop])
    target = path(project, tile["stain"], tile["tile_id"])
    target.parent.mkdir(parents=True, exist_ok=True)
    save_npz_atomic(target, layers=stack, layer=np.array([r[0] for r in rows], np.int32), label=np.array([r[1] for r in rows], np.int64),
                    x=np.array([r[2] for r in rows], float), y=np.array([r[3] for r in rows], float), source=np.array([r[4] for r in rows]),
                    inner=inner, threshold=np.array(field.threshold), version=np.array(VERSION), pixel_size_um=np.array(field.pixel_size_um),
                    store=np.array(_store_stamp(project, tile)))
    return len(rows)


def load(project: Project, stain: str, tile_id: str) -> dict | None:
    """A field's saved candidates (`compute`), None when they have not been found yet."""
    target = path(project, stain, tile_id)
    if not target.exists():
        return None
    with np.load(target) as saved:
        out = {k: saved[k] for k in saved.files}
    out["box"] = (slice(int(out["inner"][0]), int(out["inner"][2])), slice(int(out["inner"][1]), int(out["inner"][3])))
    return out


def _overlaps(tile: dict, other: dict, context_px: int, size: tuple[int, int]) -> bool:
    x0, y0 = crop_origin(tile, context_px)
    ox, oy, ow, oh = (int(other[k]) for k in ("x_px", "y_px", "width_px", "height_px"))
    return ox < x0 + size[1] and ox + ow > x0 and oy < y0 + size[0] and oy + oh > y0


def detections(project: Project, tile: dict, size: tuple[int, int]) -> pd.DataFrame:
    """The objects the v2 detection counted (accepted candidates) in this field's picture (its own square and the
    neighbours' seen in its margin), in this field's pixels: x, y, radius_px, tile_id (the square that counted it)."""
    found = _in_picture(project, tile)
    columns = ["x", "y", "radius_px", "tile_id"]
    if found.empty:
        return pd.DataFrame(columns=columns)
    found = found[found.decision.astype(str) == "accepted"]
    moved = pd.DataFrame({"x": found.x.astype(float), "y": found.y.astype(float), "radius_px": pd.to_numeric(found.radius_px, errors="coerce"),
                          "tile_id": found.tile_id.astype(str)})
    seen = moved.x.between(0, size[1], inclusive="left") & moved.y.between(0, size[0], inclusive="left")  # only those in this picture
    return moved[seen].reset_index(drop=True)

def counted(saved: dict, found: pd.DataFrame) -> tuple[list[int], pd.DataFrame]:
    """Which saved candidates the pipeline counted (each counted object goes to the nearest candidate centre within
    `MATCH_PX`), and the counted objects no candidate explains (found by an older segmentation: the candidates are out
    of date for them)."""
    x, y = saved["x"], saved["y"]
    chosen: list[int] = []
    unexplained = []
    for row in found.itertuples():
        d = np.hypot(x - row.x, y - row.y) if len(x) else np.array([])
        i = int(d.argmin()) if len(d) else -1
        if i >= 0 and d[i] <= MATCH_PX and i not in chosen:
            chosen.append(i)
        else:
            unexplained.append(row.Index)
    return chosen, found.loc[unexplained]


def outlines(project: Project, tile: dict, shape: tuple[int, int]) -> np.ndarray | None:
    """The outlines of the field's own counted objects (each accepted candidate's outline in the store, the one every
    view draws: `candidate_store.ai_outline`), as a label image of the field picture's `shape`; None before the v2
    detection has reached the core image."""
    from stainid.labels import candidate_store  # noqa: PLC0415

    found = _in_picture(project, tile)
    if found.empty:
        return None
    own = found[found.own.astype(bool) & (found.decision.astype(str) == "accepted")]
    image = np.zeros(shape, np.int32)
    for label, (_, row) in enumerate(own.iterrows(), start=1):
        mask = _draw(candidate_store.ai_outline(row), shape)
        if mask is not None:
            image[mask & (image == 0)] = label
    return image
