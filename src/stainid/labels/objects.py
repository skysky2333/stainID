"""The labelled objects of a set of labels, one row per object: what people said, the AI's call and the object's size.

Labels about one object make one row, keyed as every reader keys objects (`store.object_keys` through
`decisions.keys`: the candidate the label names, else the candidate at its position, else its field and rounded
position), and counted by the one rule (each person's latest label, `store.latest_say`; the majority, `store.tally`).
Positions are in each label's own frame (`labels.frames`), tile-frame imports already moved into the field picture.
Detection's call and the object's radius come from the v2 candidate store, the one source of detection's calls
(`candidate_store.calls_of`, the candidate the object is about); an object no candidate is about, on a core the store
has, is one detection never proposed (its negative). On a core the store does not have, detection has not run: no call.
"""
from __future__ import annotations

import pandas as pd

from stainid.labels import candidate_store, frames, store
from stainid.labels import vocabulary as vocab
from stainid.labels.vocabulary import Vocabulary
from stainid.project import Project

COLUMNS = ["tile_id", "x", "y", "value", "values", "labels", "n", "sources", "time", "ai_value", "ai_probability", "radius_px"]
GROUPED = [*COLUMNS[:9], "identity", "subtype", "object"]


def group(labels: pd.DataFrame, vocabulary: Vocabulary, keys: pd.Series | None = None) -> pd.DataFrame:
    """One row per object of these class labels (of one stain), the objects keyed by `keys` (by label index; default
    `store.object_keys` of the labels alone): the majority class of each person's latest label (`store.tally`) as
    `Vocabulary.display` names it (identity, and the subtype most of the people who typed it gave, or
    `Vocabulary.disputed` when they are split on the type; "" when people are split on the identity; the class said
    when everyone said "unsure"), its `identity` and `subtype` ids, every label (the history), the number of people,
    newest time."""
    if labels.empty:
        return pd.DataFrame(columns=GROUPED)
    rows = store.classes(labels, vocabulary.stain, vocabulary)
    keys = store.object_keys(rows) if keys is None else keys.reindex(rows.index)
    rows = rows.assign(object=keys.to_numpy(object), t=pd.to_numeric(rows.time, errors="coerce"),
                       shown=[vocabulary.display(i, s) for i, s in zip(rows.identity, rows.subtype)])
    latest = store.latest_say(rows, keys)
    counted = store.tally(latest).set_index("object") if len(latest) else pd.DataFrame()
    out = []
    for key, g in rows.groupby("object", sort=False):
        mine = latest[latest.object == key]
        if key in counted.index:
            identity = str(counted.at[key, "value"])
            typed = mine.subtype[(mine.identity == identity) & (mine.subtype != "") & (mine.role != vocab.SKIP)] if identity else mine.subtype.iloc[:0]
            subtype = str(counted.at[key, "subtype"]) if identity else ""
        else:  # only "unsure": that
            identity, subtype, typed = str(mine.identity.iloc[-1]), "", mine.subtype.iloc[:0]
        shown = "" if not identity else vocabulary.disputed(identity) if len(typed) and not subtype else vocabulary.display(identity, subtype)
        out.append({"tile_id": g.tile_id.iloc[0], "x": float(g.x.iloc[0]), "y": float(g.y.iloc[0]), "value": shown,
                    "values": sorted(set(g.shown)), "identity": identity, "subtype": subtype, "object": key,
                    "labels": [{"value": r.shown, "identity": r.identity, "subtype": r.subtype, "source": r.source, "time": None if pd.isna(r.t) else float(r.t)}
                               for r in g.itertuples()],
                    "n": int(mine.source.nunique()), "sources": sorted(set(g.source)), "time": float(g.t.max()) if g.t.notna().any() else None})
    return pd.DataFrame(out, columns=GROUPED).sort_values(["tile_id", "x", "y"], kind="stable").reset_index(drop=True)


def with_ai(project: Project, tiles: pd.DataFrame, objects: pd.DataFrame, stain: str) -> pd.DataFrame:
    """The objects with detection's call (`ai_value`, as labels write it), its probability and the object's radius,
    from the v2 store (`candidate_store.calls_of`) for the candidate each object is about. An object no candidate is
    about, on a core the store has, is detection's negative (it never proposed it); None where the store has no
    candidates for the core. A label drawn on a whole core image names the core as its field (`tile_id`)."""
    if objects.empty:
        return objects.assign(ai_value=[], ai_probability=[], radius_px=[])
    calls = candidate_store.calls_of(project, stain, objects.object)
    on_store = candidate_store.cores(project, stain)
    core_of = tiles.drop_duplicates("tile_id").set_index("tile_id").core_id.astype(str).to_dict() if len(tiles) and "core_id" in tiles else {}
    negative = candidate_store.negative_class(vocab.of(project, stain))
    values, probabilities, radii = [], [], []
    for key, tile in zip(objects.object, objects.tile_id):
        if core_of.get(tile, tile) not in on_store:
            values.append(None)
            probabilities.append(None)
            radii.append(None)
            continue
        if key in calls.index:
            hit = calls.loc[key]
            values.append(str(hit.value))
            probabilities.append(None if pd.isna(hit.probability) else float(hit.probability))
            radii.append(None if pd.isna(hit.radius_px) else float(hit.radius_px))
            continue
        values.append(negative)
        probabilities.append(None)
        radii.append(None)
    return objects.assign(ai_value=values, ai_probability=probabilities, radius_px=radii)


def labelled(project: Project, tiles: pd.DataFrame, labels: pd.DataFrame, stain: str) -> pd.DataFrame:
    """Every object these labels (of any task) give a class of this stain, in their own frames, with the AI's call."""
    from stainid.labels import decisions  # noqa: PLC0415

    mine = labels[(labels.task == "class") & (labels.stain == stain) & labels.x.notna()]
    mine = frames.in_field_frame(mine, tiles, project.context_px)
    return with_ai(project, tiles, group(mine, vocab.of(project, stain), decisions.keys(project, stain, mine, tiles)), stain)
