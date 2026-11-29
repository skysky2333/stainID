"""Where labelling stands, per stain: coverage, what people said, how often people agree, and how the AI compares.

How the AI compares is measured on every real object people labelled (`detection`), not only on the objects the
detection step proposed. Detection's calls come from the v2 candidate store only (`candidate_store.calls_of`, the one
source of detection's calls, as the Cores view and `labels.compare` read them): a real object no candidate is about
(`decisions.consensus` keys objects by candidate, old labels matched by position) on a core the store has is one the AI
never proposed, a missed object like one it proposed but rejected. On cores the store does not have, detection has
not run: those objects have no call. The older figure, among proposed objects only (`ai`), is kept for comparison.
"""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

import pandas as pd

from stainid import cache
from stainid import exclusions as excluded_areas
from stainid.labels import added, candidate_store, compare, decisions, frames, pool, store
from stainid.labels import vocabulary as vocab
from stainid.labels.tasks import positive
from stainid.project import Project

_CACHE: dict[tuple, tuple[tuple, dict]] = {}
_MAKING: dict[tuple, threading.Lock] = {}  # one count at a time per project and stain (the warm-up and a page share it)
_MAKING_LOCK = threading.Lock()
SPLIT = "people disagree"  # an object people labelled differently, as many for one class as for another
VERSION = 2  # how the counts are made; a saved overview of another version is made again (2: detection's calls from the v2 store only)


def match(consensus: pd.DataFrame, calls: pd.DataFrame | None, stain: str, prepared: set[str] | None = None) -> pd.DataFrame:
    """Each consensus object with detection's call on the candidate it is about (`calls`: `candidate_store.calls_of`),
    and whether the detection step proposed the object at all: True (it is a candidate), False (no candidate, on a
    field or whole core image in `prepared`, which the store has: the AI never proposed it) or None (it cannot tell)."""
    prepared = prepared or set()
    known = set(calls.index) if calls is not None else set()
    out, proposed = [], []
    for candidate, tile in zip(consensus.candidate.fillna("").astype(str), consensus.tile_id):
        if candidate in known:
            out.append(str(calls.at[candidate, "value"]))
            proposed.append(True)
        else:
            out.append(None)
            proposed.append(False if tile in prepared else None)
    out = [None if isinstance(c, float) and pd.isna(c) else c for c in out]
    return consensus.assign(ai_value=out, ai_positive=[None if c is None else positive(stain, c) for c in out], proposed=proposed)


def detection(matched: pd.DataFrame) -> dict:
    """How many of the real objects people labelled the AI finds, and why it misses the others: never proposed (no
    candidate there) or proposed but rejected. Real objects on fields that are not prepared cannot be checked."""
    real = matched[matched.positive.astype(object).eq(True)]
    never = int(real.proposed.astype(object).eq(False).sum())
    proposed = real[real.proposed.astype(object).eq(True) & real.ai_positive.notna()]
    found = int(proposed.ai_positive.astype(bool).sum())
    rejected = int(len(proposed) - found)
    n = found + rejected + never
    share = (lambda k: k / n if n else None)
    return {"real": n, "found": found, "never_proposed": never, "rejected": rejected, "recall": share(found),
            "never_proposed_share": share(never), "rejected_share": share(rejected), "not_checked": int(len(real) - n)}


def class_counts(consensus: pd.DataFrame, vocabulary: vocab.Vocabulary) -> list[dict]:
    """Labelled objects per identity (in the order of their keys, then classes it no longer has), with how many of
    them carry each subtype and how many no type; objects people are split on are left out."""
    by_identity = {i: g for i, g in consensus.groupby("value") if i} if len(consensus) else {}
    known = [c.id for c in vocabulary.by_key()]  # the order of the keys, as every page lists the classes
    out = []
    for identity in [*known, *sorted(set(by_identity) - set(known))]:
        found, group = vocabulary.identity(identity), by_identity.get(identity)
        if group is None and (found is None or found.hidden):
            continue
        n = 0 if group is None else len(group)
        subtypes = pd.Series(dtype=int) if group is None else group.subtype[group.subtype != ""].value_counts()
        names = [(s.id, s.name) for s in found.subtypes if not s.hidden or s.id in subtypes] if found else []
        names += [(s, s) for s in subtypes.keys() if s not in {i for i, _ in names}]
        out.append({"id": identity, "name": found.name if found else identity, "role": vocabulary.role(identity), "objects": n,
                    "subtypes": [{"id": i, "name": name, "objects": int(subtypes.get(i, 0))} for i, name in names],
                    "untyped": n - int(subtypes.sum())})
    return out


def stain_overview(project: Project, stain: str, labels: pd.DataFrame, tiles: pd.DataFrame) -> dict:
    fields = set(tiles.tile_id[tiles.stain == stain])
    mine = labels[labels.stain == stain]
    reviewed = store.reviewed_fields(labels, stain)
    vocabulary = vocab.of(project, stain)
    consensus = decisions.consensus(project, stain, labels, tiles)  # by candidate, as training counts
    on_store = candidate_store.cores(project, stain)
    stored_fields = set(tiles.tile_id[(tiles.stain == stain) & tiles.core_id.astype(str).isin(on_store)]) if on_store and "core_id" in tiles else set()
    prepared = stored_fields | pool.prepared(project, stain)
    calls = candidate_store.calls_of(project, stain, consensus.candidate) if len(consensus) else None
    matched = match(consensus, calls, stain, stored_fields | set(on_store)) if len(consensus) \
        else consensus.assign(ai_value=[], ai_positive=[], proposed=[])  # on_store: labels drawn on a whole core image name the core
    judged = matched[matched.ai_positive.notna() & matched.positive.notna()]
    human, ai = judged.positive.astype(bool).to_numpy(), judged.ai_positive.astype(bool).to_numpy()
    multi = consensus[consensus.n >= 2]
    outlines = mine[mine.task == "outline"]
    return {
        "stain": stain,
        "fields": len(fields),
        "fields_prepared": len(prepared & fields),
        "fields_reviewed": len(set(reviewed) & fields),
        "fields_with_labels": len(set(consensus.tile_id) & fields),
        "objects_labelled": int(len(consensus)),
        "objects_added": int(matched.ai_value.isna().sum()),
        "values": {k: int(v) for k, v in pd.Series([vocabulary.display(i, s) if i else SPLIT for i, s in zip(consensus.value, consensus.subtype)],
                                                     dtype=object).value_counts().items()},
        "classes": class_counts(consensus, vocabulary),
        "outlines": int(outlines.drop_duplicates("id").shape[0]),
        "outlines_edited": int((~outlines.confirmed.astype(bool)).sum()),
        "people": sorted(set(mine.source)),
        "agreement": float((multi.agreement == 1).mean()) if len(multi) else None,
        "objects_with_several_labels": int(len(multi)),
        "ai": {"n": int(len(judged)), "agreement": float((human == ai).mean()) if len(judged) else None,
               "precision": float((human & ai).sum() / ai.sum()) if ai.sum() else None,
               "recall": float((human & ai).sum() / human.sum()) if human.sum() else None},
        "detection": detection(matched),
        "added": added.summary(project, stain, labels),
        "tags": {k: int(v) for k, v in mine[mine.task == "tag"].drop_duplicates(["tile_id", "value"]).value.value_counts().items()},
        # people against detection on the candidates they decided (the comparison the Cores view's Annotations layer shows)
        "vs_detection": compare.summary(project, stain, tiles) if on_store else None,
    }


def _saved_path(project: Project, stain: str) -> Path:
    from stainid import disk_cache  # noqa: PLC0415

    return disk_cache.path(project.root, "label_overview", f"{stain}.json")


def _saved(project: Project, stain: str, digest: str) -> dict | None:
    """The overview a server worked out before from the same inputs (it outlives restarts: a cold server answers at
    once when nothing changed since)."""
    from stainid import disk_cache  # noqa: PLC0415

    path = _saved_path(project, stain)
    try:
        found = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if found.get("digest") != digest:
        return None
    disk_cache.used(path)
    return found.get("overview")


def _save(project: Project, stain: str, digest: str, value: dict) -> None:
    from stainid import disk_cache  # noqa: PLC0415

    try:
        disk_cache.write(_saved_path(project, stain), json.dumps({"digest": digest, "overview": value}).encode())
    except (OSError, TypeError, ValueError):
        pass


def cached_stain_overview(project: Project, stain: str, root: Path, tiles: pd.DataFrame) -> dict:
    """`stain_overview`, worked out again only when a label is saved, a pool field is (re)built, detection writes this
    stain's candidates, an area is edited or the way it counts changes (`VERSION`); kept in memory and in the project's
    cache (`label_overview`)."""
    key = (str(project.root), stain)
    stamp = (VERSION, store.signature(root), pool.signature(project, stain), added.signature(project, stain), len(tiles), vocab.of(project, stain),
             cache.signature(candidate_store.folder(project, stain)), excluded_areas.signature(project, stain))
    kept = _CACHE.get(key)
    if kept is not None and kept[0] == stamp:
        return kept[1]
    with _MAKING_LOCK:
        lock = _MAKING.setdefault(key, threading.Lock())
    with lock:
        kept = _CACHE.get(key)
        if kept is not None and kept[0] == stamp:
            return kept[1]
        digest = hashlib.sha1(json.dumps([key, stamp], default=repr).encode()).hexdigest()
        value = _saved(project, stain, digest)
        if value is None:
            labels = frames.in_field_frame(excluded_areas.drop_excluded(project, store.current(root)), tiles, project.context_px)
            value = stain_overview(project, stain, labels, tiles)
            _save(project, stain, digest, value)
        _CACHE[key] = (stamp, value)
        return value
