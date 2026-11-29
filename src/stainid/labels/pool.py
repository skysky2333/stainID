"""The candidate pool: every object the detection step considers in a field, with its features and the AI's call.

Candidates and features come from exactly the code the detection pipeline runs (training/candidates.py), so a label on
a pool object can train the stain model directly. The AI's call is detection's call as the v2 store has it now: the
store's candidate at the same position (`candidate_store.match`), in the label words the pool keeps; a position with no
candidate, or a rejected one, is a negative. It is looked up whenever a field is read (`load_field`, `all_objects`),
so a pool built before the calls changed never serves the old ones; the call saved in the file is used only where the
v2 detection has not reached the core image (or for objects imported from earlier label sets on images outside the
project's tiles). One CSV per field: `pool/<stain>/<tile_id>.csv`; imported objects live in the same place, marked
incomplete.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load

from stainid.labels.tasks import MODEL_KEY, NEGATIVE, ai_value
from stainid.project import Project
from stainid.sampling.tiles import known_tile_rows
from stainid.tables import write_text_atomic
from stainid.training import candidates

MATCH_PX = 4.0
KEEP = ("candidate_source", "equivalent_diameter_um", "normalized_inner_dab", "soma_dab_p90", "soma_area_um2")
GENERIC_POSITIVE = {"NeuN": "NeuN+ neuron", "6E10": "plaque", "AT8": "tau+ neuron"}


def folder(project: Project, stain: str) -> Path:
    return project.output("reviews") / "pool" / stain


def path(project: Project, stain: str, tile_id: str) -> Path:
    return folder(project, stain) / f"{tile_id}.csv"


def feature_names(project: Project, stain: str) -> list[str] | None:
    names = folder(project, stain) / "features.json"
    return json.loads(names.read_text())["feature_names"] if names.exists() else None


def _check_names(project: Project, stain: str, names: list[str]) -> None:
    known = feature_names(project, stain)
    if known is None:
        folder(project, stain).mkdir(parents=True, exist_ok=True)
        write_text_atomic(folder(project, stain) / "features.json", json.dumps({"feature_names": names}))
    elif known != names:
        raise ValueError(f"The {stain} candidate features changed since the pool was built; move {folder(project, stain)} aside and prepare again")


def model_probability(project: Project, stain: str, matrix: np.ndarray, names: list[str]) -> tuple[np.ndarray, float]:
    """The active model's probability for each candidate, and its decision threshold. A network model scores images,
    not these features: its bundle's forest (the model it replaced) stands in, at that forest's own cut-off."""
    bundle = load(project.model(MODEL_KEY[stain]))
    if bundle.get("kind") == "network":
        return bundle["classifier"].predict_proba(matrix)[:, 1], float(bundle["fallback_threshold"])
    if stain == "NeuN":
        return bundle["classifier"].predict_proba(matrix[:, bundle["usable_features"]])[:, 1], float(bundle["context_threshold"])
    if stain == "6E10":
        return bundle["identity_classifier"].predict_proba(matrix)[:, 1], float(bundle["identity_threshold"])
    return bundle["classifier"].predict_proba(matrix)[:, 1], float(bundle["probability_threshold"])


def _number(value) -> float:
    return np.nan if value is None or value == "" else float(value)


def _radius(row: dict, pixel_size_um: float) -> float:
    diameter = _number(row.get("equivalent_diameter_um"))
    if not np.isfinite(diameter):
        area = next((a for a in (_number(row.get("soma_area_um2")), _number(row.get("area_um2"))) if np.isfinite(a)), 50.0)
        diameter = 2 * np.sqrt(area / np.pi)
    return 0.5 * diameter / pixel_size_um


def _word(stain: str, decision, klass, subtype) -> str:
    """A v2 candidate's call in the label words the pool keeps (`tasks.ai_value`): a reject is the stain's negative."""
    subtype = "" if pd.isna(subtype) else str(subtype)
    if str(decision) != "accepted":
        return NEGATIVE[stain]
    if stain == "6E10":
        return ai_value(stain, {"small": "small_plaque"}.get(subtype, subtype)) if subtype in ("compact", "diffuse", "small") else GENERIC_POSITIVE[stain]
    if stain == "AT8":
        return ai_value(stain, "tau_neuron", subtype == "mature tangle")
    return ai_value(stain, "neuron")


def _ai_calls(project: Project, tile: dict, x: np.ndarray, y: np.ndarray) -> list[str] | None:
    """Detection's call on the object at each of these positions (field pixels of `tile`): the v2 store's candidate
    there (`candidate_store.match`, within the radius every page matches with), in the pool's label words; a position
    with no candidate is a negative. None where the v2 detection has not reached the field's core image."""
    from stainid.labels import candidate_store  # noqa: PLC0415 (it reads the pool)

    stain = tile["stain"]
    core_id = str(tile.get("core_id", ""))
    if core_id not in candidate_store.cores(project, stain):
        return None
    labels = pd.DataFrame({"tile_id": str(tile["tile_id"]), "x": np.asarray(x, float), "y": np.asarray(y, float)})
    ids = candidate_store.match(project, stain, labels, pd.DataFrame([tile]))
    calls = candidate_store.core_calls(project, stain, [core_id]).drop_duplicates("candidate_id").set_index("candidate_id")
    return [NEGATIVE[stain] if c is None or c not in calls.index else _word(stain, calls.at[c, "decision"], calls.at[c, "class"], calls.at[c, "subtype"])
            for c in ids]


def _current(project: Project, stain: str, tile_id: str, frame: pd.DataFrame | None) -> pd.DataFrame | None:
    """A field's pool with detection's calls as the v2 store has them now (`_ai_calls`); as saved for a field outside
    the project's tiles or whose core image the v2 detection has not reached."""
    if frame is None or frame.empty or "ai_value" not in frame:
        return frame
    tile = known_tile_rows(project).get(tile_id)
    if tile is None:
        return frame
    calls = _ai_calls(project, {**tile, "stain": stain}, frame.x.to_numpy(float), frame.y.to_numpy(float))
    return frame if calls is None else frame.assign(ai_value=calls)


def _store_stamp(project: Project, stain: str, tile_ids) -> tuple:
    """Changes whenever the v2 store's table of one of these fields' core images is written (its calls may change)."""
    from stainid import candidates as store  # noqa: PLC0415

    tiles = known_tile_rows(project)
    out = []
    for core_id in sorted({tiles[t]["core_id"] for t in tile_ids if t in tiles}):
        try:
            stat = store.path(project, stain, core_id).stat()
            out.append((core_id, stat.st_mtime_ns, stat.st_size))
        except FileNotFoundError:
            out.append((core_id, None, None))
    return tuple(out)


def build(project: Project, tile: dict, loader: candidates.FieldLoader) -> pd.DataFrame:
    stain = tile["stain"]
    field = loader.load(tile)
    rows, matrix, names = candidates.EXTRACT[stain](loader, field)
    if not rows:
        frame = pd.DataFrame(columns=["x", "y", "radius_px", "ai_value", "ai_probability", "tma", "complete"])
    else:
        _check_names(project, stain, names)
        probability, _ = model_probability(project, stain, matrix, names)
        x = np.array([float(r["centroid_x_px"]) for r in rows])
        y = np.array([float(r["centroid_y_px"]) for r in rows])
        frame = pd.DataFrame({"x": x.round(1), "y": y.round(1), "radius_px": [round(_radius(r, field.pixel_size_um), 1) for r in rows],
                              "ai_value": _ai_calls(project, tile, x, y) or [None] * len(x), "ai_probability": probability.round(4), "tma": str(tile["tma"]), "complete": True})
        frame = pd.concat([frame, pd.DataFrame([{k: r.get(k) for k in KEEP if k not in names} for r in rows]), pd.DataFrame(matrix, columns=names)], axis=1)
    target = path(project, stain, tile["tile_id"])
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False)
    return frame


def load_field(project: Project, stain: str, tile_id: str) -> pd.DataFrame | None:
    """One field's pool, with detection's calls as they are now (`_current`)."""
    target = path(project, stain, tile_id)
    return _current(project, stain, tile_id, pd.read_csv(target, dtype={"tma": str})) if target.exists() else None


def prepared(project: Project, stain: str) -> set[str]:
    """Fields whose full pool is built (not just objects imported from earlier label sets)."""
    out = set()
    for csv in folder(project, stain).glob("*.csv") if folder(project, stain).exists() else []:
        with csv.open() as handle:
            header = handle.readline().rstrip("\n").split(",")
            first = handle.readline().rstrip("\n").split(",")
        if "complete" in header and (len(first) < len(header) or first[header.index("complete")] == "True"):
            out.add(csv.stem)
    return out


def prepare(project: Project, stain: str, tile_ids: list[str], redo: bool = False) -> None:
    """Build the pool for these fields (skipping finished ones unless redo)."""
    tiles = known_tile_rows(project)
    done = set() if redo else prepared(project, stain)
    todo = [t for t in tile_ids if t not in done]
    loader = candidates.FieldLoader(project)
    from stainid.jobs import units

    for number, tile_id in enumerate(todo, start=1):
        units.boundary(f"{number - 1} fields prepared")  # each field's pool is saved as it is built
        frame = build(project, tiles[tile_id], loader)
        print(f"[{number}/{len(todo)}] {tile_id}: {len(frame)} candidates", flush=True)
    print(f"{len(tile_ids) - len(todo)} of {len(tile_ids)} fields were already prepared", flush=True)


def add_imported(project: Project, stain: str, tile_id: str, rows: pd.DataFrame) -> None:
    """Objects from an earlier label set (with their saved features), unless the field's full pool already exists."""
    target = path(project, stain, tile_id)
    old = load_field(project, stain, tile_id)
    if old is not None and old.complete.astype(str).eq("True").all() and len(old):
        return
    frame = rows if old is None else pd.concat([old, rows], ignore_index=True)
    frame = frame.assign(rx=frame.x.round(), ry=frame.y.round()).drop_duplicates(["rx", "ry"]).drop(columns=["rx", "ry"])
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False)


def generic_calls(stain: str, probability: np.ndarray, threshold: float) -> list[str]:
    return [GENERIC_POSITIVE[stain] if p >= threshold else NEGATIVE[stain] for p in probability]


def nearest(pool: pd.DataFrame, x: float, y: float, tolerance: float = MATCH_PX) -> int | None:
    if pool is None or pool.empty:
        return None
    d = np.hypot(pool.x.to_numpy(float) - x, pool.y.to_numpy(float) - y)
    return int(d.argmin()) if d.min() <= tolerance else None


_ALL: dict[tuple[str, str], tuple[tuple, pd.DataFrame]] = {}


def _files(project: Project, stain: str) -> list[Path]:
    return sorted(folder(project, stain).glob("*.csv")) if folder(project, stain).exists() else []


def signature(project: Project, stain: str) -> tuple:
    """Changes whenever a pool file of this stain is added or rewritten."""
    return tuple((f.name, f.stat().st_mtime_ns) for f in _files(project, stain))


def all_objects(project: Project, stain: str) -> pd.DataFrame:
    """Every pool object of a stain (position, size, AI call as it is now: `_current`), reloaded only when a pool file
    or the v2 store's table of one of its core images changes."""
    files = _files(project, stain)
    stamp = (tuple((f.name, f.stat().st_mtime_ns) for f in files), _store_stamp(project, stain, [f.stem for f in files]))
    cache_key = (str(project.root), stain)
    if cache_key in _ALL and _ALL[cache_key][0] == stamp:
        return _ALL[cache_key][1]
    columns = ["x", "y", "radius_px", "ai_value", "ai_probability", "tma", "complete"]
    frames = [_current(project, stain, f.stem, pd.read_csv(f, usecols=lambda c: c in columns, dtype={"tma": str})).assign(tile_id=f.stem) for f in files]
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=[*columns, "tile_id"])
    _ALL[cache_key] = (stamp, frame)
    return frame
