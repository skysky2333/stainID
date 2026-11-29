from __future__ import annotations

import gzip
import json
import logging
import re

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Request, Response

from stainid.api import placeholders, pyramid, store_view
from stainid.api.state import ProjectState, get_state
from stainid.api.util import records

router = APIRouter(tags=["cohort"])
log = logging.getLogger(__name__)
CORE_COLUMNS = ["core_id", "tma", "core_label", "donor_id", "sample_region_id", "region", "disease_group", "technical_replicate"]
GRID_THUMB = 256
IMAGE_COLUMNS = 6  # pictures per row of an image set or whole-slide project on the Cores page
OBJECT_COLUMNS = ["x", "y", "radius_px", "model_class", "probability", "area_um2"]
V2_OBJECT_COLUMNS = [*OBJECT_COLUMNS, "reason", "candidate_id", "class", "subtype"]  # class, subtype: the label class (its colour)
OUTLINE_COLUMNS = ["x", "y", "area_um2", "rings"]
GZIP_MIN_BYTES = 1024


def _tma_order(tma: str) -> tuple:
    return (len(tma), tma)


def _position(label: str) -> tuple[int, str]:
    """'B-12' -> (12, 'B'): reading order is row by row."""
    column, _, row = str(label).partition("-")
    return (int(row) if row.isdigit() else 0, column)


def _cores(state: ProjectState) -> pd.DataFrame:
    """One row per core and stain that has an image (else per analysed core and stain)."""
    source = state.core_images if not state.core_images.empty else state.analysis_tiles
    if source.empty:
        return source
    source = source.drop_duplicates(["core_id", "stain"])
    missing = [c for c in CORE_COLUMNS if c not in source]
    if missing and not state.analysis_tiles.empty:  # an older core list: the rest of the core's details come from the tiles
        details = state.analysis_tiles.drop_duplicates("core_id")[["core_id", *[c for c in missing if c in state.analysis_tiles]]]
        source = source.merge(details, on="core_id", how="left")
    return source


@router.get("/cohort")
def cohort() -> dict:
    """The TMAs and stains there are pictures of (cheap: no pipeline outputs are looked at)."""
    cores = _cores(get_state())
    if cores.empty:
        return {"tmas": [], "stains": []}
    tmas = [{"tma": tma, "cores": int(group.core_id.nunique()), "stains": sorted(group.stain.unique())}
            for tma, group in sorted(cores.groupby(cores.tma.astype(str)), key=lambda item: _tma_order(item[0]))]
    return {"tmas": tmas, "stains": sorted(cores.stain.unique())}


@router.get("/cores")
def cores(tma: str | None = None) -> list[dict]:
    tiles = get_state().analysis_tiles
    if tma:
        tiles = tiles[tiles.tma.astype(str) == tma]
    table = tiles.groupby(CORE_COLUMNS, dropna=False).stain.apply(lambda s: sorted(set(s))).reset_index(name="stains")
    return records(table)


@router.get("/tmas/{tma}/layout")
def layout(tma: str) -> list[dict]:
    frame = get_state().layout
    return records(frame[frame.tma.astype(str) == tma])


def _detection(state: ProjectState, core_id: str, stain: str) -> str:
    """Whether detection has run on one core image ("done" | "not_run"): whether the v2 store has it."""
    return "done" if store_view.available(state.project, core_id, stain) else "not_run"


@router.get("/tmas/{tma}/grid")
def grid(tma: str, stain: str, prepare: bool = True) -> dict:
    """Every position of one TMA for one stain: the core there, whether its thumbnail can be asked for now (`thumb`;
    the ones that need their whole image decoded first are queued when `prepare`), a tiny stand-in picture until the
    thumbnail is made (`placeholder`), and whether detection has run on it."""
    state = get_state()
    cores = _cores(state)
    cores = cores[(cores.tma.astype(str) == tma) & (cores.stain == stain)] if not cores.empty else cores
    by_label = {str(r["core_label"]): r for r in cores.to_dict("records")}
    names: dict[str, str] = {}
    if not state.project.is_tma:  # image sets and slide regions have no array: shown in reading order, IMAGE_COLUMNS to a row
        ordered = sorted(by_label)
        names = {f"{chr(65 + i % IMAGE_COLUMNS)}-{i // IMAGE_COLUMNS + 1}": label for i, label in enumerate(ordered)}
        by_label = {position: by_label[label] for position, label in names.items()}
    layout = state.layout[state.layout.tma.astype(str) == tma] if not state.layout.empty and state.project.is_tma else state.layout.iloc[:0]
    positions = {str(r["core_label"]): r for r in layout.to_dict("records")}
    labels = sorted(set(positions) | set(by_label), key=_position)
    pictured = not state.core_images.empty
    cells, waiting, stand_ins = [], 0, None
    for label in labels:
        core, place = by_label.get(label), positions.get(label, {})
        cell = {"core_label": label, "tissue_control": _text(place.get("tissue_control")), "core_id": None, **({"name": names[label]} if names else {})}
        if core is not None:
            core_id = str(core["core_id"])
            thumb = pyramid.thumbnail_state(state, core_id, stain, GRID_THUMB) if pictured else None
            if thumb == "slow" and prepare:
                pyramid.prepare_thumbnail(state, core_id, stain)
                waiting += 1
            if thumb != "ready" and stand_ins is None:
                stand_ins = placeholders.for_tma(state.project, tma, stain)
            cell.update({k: _text(core.get(k, place.get(k))) for k in ("core_id", "donor_id", "region", "disease_group", "technical_replicate")},
                        thumb=thumb in ("ready", "quick"), placeholder=(stand_ins or {}).get(label) if thumb != "ready" else None,
                        detection=_detection(state, core_id, stain))
        cells.append(cell)
    columns = sorted({_position(c["core_label"])[1] for c in cells}, key=lambda c: (len(c), c))
    rows = sorted({_position(c["core_label"])[0] for c in cells})
    done = sum(c.get("detection") == "done" for c in cells)
    return {"tma": tma, "stain": stain, "columns": columns, "rows": rows, "cells": cells, "thumbs_waiting": waiting, "positional": bool(names),
            "detection": {"done": done, "total": sum(c["core_id"] is not None for c in cells)}}


def _text(value) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)


def _neighbours(state: ProjectState, core_id: str, tma: str) -> dict:
    cores = _cores(state)
    ids = sorted(set(cores[cores.tma.astype(str) == tma].core_id), key=lambda c: _position(re.sub(r"^.*?_", "", c)))
    at = ids.index(core_id) if core_id in ids else -1
    return {"previous": ids[at - 1] if at > 0 else None, "next": ids[at + 1] if 0 <= at < len(ids) - 1 else None}


@router.get("/cores/{core_id}")
def core(core_id: str) -> dict:
    state = get_state()
    tiles = state.analysis_tiles
    tiles = tiles[tiles.core_id == core_id] if not tiles.empty else tiles
    images = state.core_images[state.core_images.core_id == core_id] if not state.core_images.empty else state.core_images
    if tiles.empty and images.empty:
        raise HTTPException(404, f"unknown core {core_id}")
    first = (tiles if not tiles.empty else images).iloc[0]
    image_columns = [c for c in ("stain", "native_width_px", "native_height_px", "pixel_width_um", "tissue_fraction", "tissue_status") if c in images]
    return {
        **{k: _text(first.get(k)) for k in CORE_COLUMNS},
        "images": records(images[image_columns].sort_values("stain")) if not images.empty else [],
        "neighbours": _neighbours(state, core_id, str(first["tma"])),
        "slide": _slide_of(state, core_id),
    }


def _slide_of(state: ProjectState, core_id: str) -> dict | None:
    """A region of a whole slide: the slide and where the region lies on it (the Cores view shows the slide instead)."""
    from stainid.api import slide_pyramid  # noqa: PLC0415

    found = slide_pyramid.slide_of(state, core_id)
    region = found.find(core_id) if found is not None else None
    if region is None:
        return None
    return {"slide_id": found.slide_id, "stain": found.stain, "x": region.x, "y": region.y, "width": region.width, "height": region.height}


def _core_tiles(state: ProjectState, core_id: str, stain: str) -> pd.DataFrame:
    tiles = state.analysis_tiles
    return tiles[(tiles.core_id == core_id) & (tiles.stain == stain)] if not tiles.empty else tiles


@router.get("/cores/{core_id}/{stain}/objects")
def core_objects(core_id: str, stain: str) -> dict:
    """Everything detection found in one core image (the v2 store: every candidate, accepted and rejected), in
    core-image pixels as rows of `columns`, the tiles of the core, whether its outlines can be asked for (`outlines`,
    see `core_outlines`) and, for AT8, the totals of its saved neuropil threads (`threads`, see `core_threads`).
    `status` "not_run" (and no rows) for a core image the v2 detection has not reached."""
    state = get_state()
    tiles = _core_tiles(state, core_id, stain)
    boxes = tiles[["x_px", "y_px", "width_px", "height_px"]].astype(int).values.tolist() if not tiles.empty else []
    if not store_view.available(state.project, core_id, stain):
        return {"status": "not_run", "tiles_done": 0, "tiles_total": len(tiles), "columns": V2_OBJECT_COLUMNS, "rows": [], "tiles": boxes,
                "outlines": False, "threads": None, "source": "v2", "unproposed": None, "outline_default": _default_outline(state, stain)}
    found = store_view.found(state.project, core_id, stain)
    rows = [list(r.values()) for r in records(found[V2_OBJECT_COLUMNS])] if not found.empty else []
    saved = store_view.threads(state.project, core_id) if stain == "AT8" else None
    return {"status": "done", "tiles_done": len(tiles), "tiles_total": len(tiles), "columns": V2_OBJECT_COLUMNS, "rows": rows, "tiles": boxes,
            "outlines": True, "threads": saved["measured"] if saved else None, "source": "v2",
            "unproposed": store_view.unproposed_count(state.project, core_id, stain), "outline_default": _default_outline(state, stain)}


@router.get("/cores/{core_id}/{stain}/outlines")
def core_outlines(core_id: str, stain: str, request: Request, outline: str = "default", part: str = "all") -> Response:
    """The outline of each detection of `objects`: rows of `columns`, where `x`, `y` are exactly that detection's position
    (to match them up), `area_um2` the outlined area and `rings` its polygons (flat [x0, y0, x1, y1, …] in core-image
    pixel indices). `status` is "not_made" before the v2 detection has reached the core image. `outline` picks which
    outline of each candidate (`store_view.OUTLINE_CHOICES`: default, stain, sam0, sam1, sam2; `outline` in the answer
    says which).
    Sent gzip-compressed when the browser accepts it (a busy core is ~1.5 MB of JSON, ~0.6 MB compressed). `part`: every
    object's outline, the kept ones' or the rejected candidates' only (`store_view.OUTLINE_PARTS`: the page asks for the
    rejects' once zoomed in close enough to draw them)."""
    if outline not in store_view.OUTLINE_CHOICES:
        raise HTTPException(400, f"outline must be one of {', '.join(store_view.OUTLINE_CHOICES)}")
    if part not in store_view.OUTLINE_PARTS:
        raise HTTPException(400, f"part must be one of {', '.join(store_view.OUTLINE_PARTS)}")
    state = get_state()
    if not store_view.available(state.project, core_id, stain):
        return _json({"status": "not_made", "columns": OUTLINE_COLUMNS, "outline": outline, "part": part, "rows": []}, request)
    return _json({"status": "done", "columns": OUTLINE_COLUMNS, "outline": outline, "part": part,
                  "rows": store_view.outline_rows(state.project, core_id, stain, outline, part)}, request)


def _default_outline(state: ProjectState, stain: str) -> str:
    """The outline the stain draws first ("sam" or "stain", `v2.params.default_outline`): what Tab starts from."""
    from stainid.v2.params import default_outline  # noqa: PLC0415

    return "stain" if default_outline(state.project, stain) == "stain" else "sam"


@router.get("/cores/{core_id}/{stain}/threads")
def core_threads(core_id: str, stain: str, request: Request, prepare: bool = True) -> Response:
    """The neuropil threads of one AT8 core image as the v2 proposal stage saved them (`store_view.threads`): rows of
    `columns`, each a thread piece's mean `width_um` and its `points` (flat [x0, y0, x1, y1, …] in core-image pixel
    indices). `status` "not_run" before that stage has reached the core image. (`prepare` is kept for older pages.)"""
    if stain != "AT8":
        raise HTTPException(404, "neuropil threads are traced on AT8 only")
    saved = store_view.threads(get_state().project, core_id)
    if saved is None:
        return _json({"status": "not_run", "tiles_done": 0, "tiles_total": 0, "pieces": 0, "length_mm": 0.0, "columns": ["width_um", "points"],
                      "rows": [], "measured": None, "saved": False}, request)
    return _json(saved, request)


@router.get("/cores/{core_id}/{stain}/unproposed")
def core_unproposed(core_id: str, stain: str, request: Request) -> Response:
    """Stained regions (brown at or above the slide threshold, at least the stain's minimum size) that no v2 candidate
    covers: rows of `columns` (core-image pixels; `rings` as for outlines). `status` "not_run" before the v2 proposals."""
    return _json(store_view.unproposed(get_state().project, core_id, stain), request)


@router.get("/cores/{core_id}/{stain}/excluded")
def core_excluded(core_id: str, stain: str) -> dict:
    """The "Excluded areas" layer of one core image: `status` ("not_made" before the v2 proposals), the mask's `width` and
    `height` (mask px) and `scale` (core-image px per mask px), and per kind its `id`, `label`, `color`, `hatch` and the
    `fraction` of the analysed area it covers (`store_view.EXCLUDED_KINDS`), and `version` (changes with the mask). The
    picture is `excluded.png?v=<version>`."""
    return store_view.excluded_info(get_state().project, core_id, stain)


@router.get("/cores/{core_id}/{stain}/excluded.png")
def core_excluded_png(core_id: str, stain: str) -> Response:
    """The excluded areas as a translucent, hatched RGBA picture at the mask's resolution (`core_excluded`); 404 before
    the v2 proposals made the mask."""
    png = store_view.excluded_png(get_state().project, core_id, stain)
    if png is None:
        raise HTTPException(404, f"the excluded areas of {core_id} {stain} are not made yet (the v2 proposals make them)")
    return Response(png, media_type="image/png", headers={"Cache-Control": "private, max-age=86400"})


def _json(content: dict, request: Request) -> Response:
    """JSON, gzip-compressed when it is worth it and the browser accepts it (a busy core's outlines are ~1.5 MB)."""
    body = json.dumps(content, separators=(",", ":")).encode()
    if len(body) > GZIP_MIN_BYTES and "gzip" in request.headers.get("accept-encoding", ""):
        return Response(gzip.compress(body, 5), media_type="application/json", headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"})
    return Response(body, media_type="application/json")
