"""Donor ids stay text: a store table keeps "0859" (read as a number it becomes 859 and no longer joins the donor
tables), and stage 5 takes each core image's donor id from the core image table, whatever an older tile table holds."""
from __future__ import annotations

import pandas as pd

from stainid import candidates as store
from stainid.v2 import measures


def test_store_table_keeps_donor_id_text(tmp_path):
    frame = pd.DataFrame({"tile_id": ["t1", "t2"], "donor_id": ["0859", "1414"], "x_px": [3, 4]})
    written = store.write_table(tmp_path / "tiles.csv.gz", frame)
    assert store.read_table(written).donor_id.tolist() == ["0859", "1414"]


def test_stage5_tiles_take_the_manifest_donor_id(tmp_path, monkeypatch):
    images = tmp_path / "core_images.csv"
    images.write_text("core_id,donor_id,stain\nLIP-1_A-2,0859,AT8\nLIP-1_A-2,0859,NeuN\n")

    class Project:
        def input(self, key):
            assert key == "core_images"
            return images

    old_tiles = pd.DataFrame({"tile_id": ["t1", "t2"], "donor_id": [859, 859]})  # as a tile table written before the fix
    monkeypatch.setattr(measures.store, "path", lambda project, stain, core_id, kind: tmp_path / "unused.csv.gz")
    monkeypatch.setattr(measures.store, "read_table", lambda path: old_tiles)
    assert measures._tiles(Project(), "AT8", "LIP-1_A-2").donor_id.tolist() == ["0859", "0859"]
    assert measures._tiles(Project(), "AT8", "LIP-9_B-1").donor_id.tolist() == [859, 859]  # not in the table: as stored
