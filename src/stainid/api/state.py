"""The projects open in the server: a cached, read-mostly view of each one's manifests and outputs, and its job queue.

Several projects can be open at once. Each request names its project (`/api/projects/<id>/...`, see `stainid.api.app`),
which sets `CURRENT` for that request only, so `get_state()` returns that project's state. A request without one (the
routes of older web apps) uses the project opened last. Nothing here changes the server's working folder or
environment, so projects never see each other's settings.
"""
from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import pandas as pd

from stainid import cache, disk_cache
from stainid.api import registry
from stainid.project import Project, load_project
from stainid.sampling.tiles import known_tiles, labelling_tiles, table

CURRENT: ContextVar[str | None] = ContextVar("stainid_project", default=None)
TUTORIAL = "stainid-tutorial"  # the id the tutorial's practice requests run under (`stainid.tutorial`, the app's middleware)


class UnknownProject(KeyError):
    """A request named a project this server does not know."""


def _read(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, **kwargs) if path.exists() else pd.DataFrame()


def _table(path: Path) -> pd.DataFrame:
    """A project table, read again only when the file changes (shared between requests: never change it in place)."""
    return table(path)


def _count(folder: Path, names) -> int:
    """How many of these file names are in the folder (one listing, see `stainid.cache.names`)."""
    existing = cache.names(folder)
    return sum(name in existing for name in names)


_TILE_ROWS: dict[str, tuple[pd.DataFrame, dict[str, int]]] = {}  # project folder -> (its tiles table, row of each tile id)


@dataclass
class ProjectState:
    project: Project
    _cache: dict = field(default_factory=dict)

    @property
    def root(self) -> Path:
        return self.project.root

    @property
    def id(self) -> str:
        return registry.project_id(self.root)

    @cached_property
    def jobs(self):
        from stainid.api.jobs import JobManager

        return JobManager(self.root, self.project.output("jobs"), name=self.project.name)

    def cache_dir(self, name: str) -> Path:
        """The folder of one kind of cache (see `stainid.disk_cache`: record what is written and read there)."""
        return disk_cache.folder(self.root, name)

    @property
    def tiles(self) -> pd.DataFrame:
        """Every tile a label, session or viewer may name (see `stainid.sampling.tiles.known_tiles`)."""
        return known_tiles(self.project)

    @property
    def analysis_tiles(self) -> pd.DataFrame:
        """The tiles detection runs on: every tissue tile of each core."""
        return _table(self.project.analysis_tiles())

    @property
    def labelling_tiles(self) -> pd.DataFrame:
        """The tiles new labelling fields are drawn from."""
        return labelling_tiles(self.project)

    @property
    def core_images(self) -> pd.DataFrame:
        return _table(self.project.input("core_images"))

    @property
    def layout(self) -> pd.DataFrame:
        return _table(self.project.input("tma_layout"))

    @property
    def donors(self) -> pd.DataFrame:
        return _table(self.project.input("donor_metadata"))

    def groups(self) -> list[dict[str, str]]:
        """Diagnostic groups in plot order: from the project settings, else as found in the data."""
        configured = self.project.config.get("groups") or []
        tiles = self.analysis_tiles
        found = sorted(set(tiles.disease_group.dropna()) if "disease_group" in tiles else set())
        codes = [g["code"] for g in configured]
        return list(configured) + [{"code": c, "label": c} for c in found if c not in codes]

    def calibration(self) -> pd.DataFrame:
        return _read(self.project.input("calibration"), dtype={"tma": str})

    def tile(self, tile_id: str) -> dict:
        """One tile's row. Found through an index of the tiles table, made once per version of the table (it is shared
        and only ever replaced, never changed in place): comparing every row took ~2 ms a call, and the idle-time
        preparation and the session pages ask for thousands."""
        tiles = self.tiles
        if "tile_id" not in tiles:
            raise KeyError(tile_id)
        kept = _TILE_ROWS.get(str(self.root))
        if kept is None or kept[0] is not tiles:
            rows: dict[str, int] = {}
            for position, name in enumerate(tiles["tile_id"].tolist()):
                rows.setdefault(name, position)  # the first row of an id, as before
            kept = (tiles, rows)
            _TILE_ROWS[str(self.root)] = kept
        position = kept[1].get(tile_id)
        if position is None:
            raise KeyError(tile_id)
        return tiles.iloc[position].to_dict()

    def core_image(self, core_id: str, stain: str) -> dict:
        rows = self.core_images[(self.core_images.core_id == core_id) & (self.core_images.stain == stain)]
        if rows.empty:
            raise KeyError(f"{core_id} {stain}")
        return rows.iloc[0].to_dict()

    def output_status(self) -> dict[str, dict[str, int]]:
        """How far detection is, per stain: core images the v2 detection has called (`detection`) and outlined
        (`masks`), from its stage manifests (`v2.run.cached_status`), and the fields Find nuclei has done."""
        from stainid.v2 import run as v2_run  # noqa: PLC0415

        tiles = self.analysis_tiles
        stages = (v2_run.cached_status(self.project) if not tiles.empty else None) or {}
        status = {}
        for stain in sorted(tiles.stain.unique()) if not tiles.empty else []:
            stain_tiles = tiles[tiles.stain == stain]
            cores = int(stain_tiles.core_id.nunique())

            def stage(name: str) -> dict:
                found = (stages.get(name) or {}).get(stain) or {}
                return {"done": int(found.get("done", 0)), "outdated": int(found.get("outdated", 0)), "total": int(found.get("total", cores)), "unit": "core images"}

            nuclei = _count(self.project.output("nuclei"), (f"{t}.npz" for t in stain_tiles.tile_id))
            status[stain] = {"detection": stage("calls"), "nuclei": {"done": nuclei, "total": len(stain_tiles), "unit": "tiles"}, "masks": stage("outlines")}
        return status


_STATES: dict[str, ProjectState] = {}  # the open projects, by id
_LAST: str | None = None  # the project opened last: requests that name no project use it
_LOCK = threading.RLock()


def _load(path: Path | str) -> ProjectState:
    """Read a project's settings into a fresh state; a project already open keeps its job runner."""
    project = load_project(path)
    state = ProjectState(project)
    old = _STATES.get(state.id)
    runner = old.__dict__.get("jobs") if old is not None else None
    if runner is not None:
        runner.root, runner.name = project.root, project.name
        state.__dict__["jobs"] = runner
    state.jobs  # start the job runner now, inside the lock, so parallel first requests share one runner
    _STATES[state.id] = state
    return state


def open_project(path: Path | str) -> ProjectState:
    """Open a project (or bring an open one forward): it becomes the project opened last, and is remembered."""
    global _LAST
    with _LOCK:
        new = registry.project_id(path) not in _STATES
        state = _load(path)
        if state.project.is_configured:
            from stainid.labels import store  # noqa: PLC0415

            store.check_layout(state.project.output("reviews"))  # an earlier release's label log: split it first (`stainid labels split`)
        _LAST = state.id
        if state.project.is_configured:
            registry.remember(state.root)
            if new:
                disk_cache.watch(state.root)
                disk_cache.know(*registry.recent_projects())  # a drive low on space takes from every project on it
                threading.Thread(target=_warm_up, args=(state,), daemon=True).start()
        return state


_WARMING = threading.Lock()  # one project's warm-up at a time: several at once take the GIL from the pages people wait for
WARM_UP_AFTER = 2.0  # seconds the first page of a project opened has to itself before the warm-up starts


def _warm_up(state: ProjectState) -> None:
    """Read what the step overview and the labels page need once, in the background, so the first page to ask for them
    does not wait for the big tables to be read (see `stainid.cache`). One project at a time, after the requests that
    opened it have had a head start."""
    time.sleep(WARM_UP_AFTER)
    with _WARMING:
        _warm_up_now(state)


def _warm_up_now(state: ProjectState) -> None:
    from stainid.labels import overview
    from stainid.workflows.steps import describe

    try:  # the annotation pages first: people may be waiting for them
        from stainid.api.routes.rounds import warm_up

        warm_up(state)
    except Exception:  # noqa: BLE001 - the pages make what they need when they ask
        pass
    try:
        describe(state.project)
        for stain in sorted(set(state.tiles.stain)) if "stain" in state.tiles else []:
            overview.cached_stain_overview(state.project, stain, state.project.output("reviews"), state.tiles)
    except Exception:  # a half-set-up project: the page that asks will say what is wrong
        pass


def reload_project(path: Path | str) -> ProjectState:
    """Read an open project's settings and tables again after a change; its job runner carries on."""
    with _LOCK:
        return _load(path)


def get_state() -> ProjectState:
    """The state of the request's project (see `CURRENT`), else of the project opened last."""
    wanted = CURRENT.get()
    if wanted == TUTORIAL:
        return tutorial_state()
    with _LOCK:
        if wanted is None:
            if _LAST in _STATES:
                return _STATES[_LAST]
            return open_project(os.environ.get("STAINID_PROJECT", "."))
        if wanted in _STATES:
            return _STATES[wanted]
        start = Path(os.environ.get("STAINID_PROJECT", ".")).resolve()
        root = start if registry.project_id(start) == wanted else registry.find(wanted)
        if root is None or not (root / "stainid.yaml").exists():
            raise UnknownProject(wanted)
        return open_project(root)


_TUTORIAL: dict = {}


def tutorial_state() -> ProjectState:
    """The tutorial's own small project (`stainid.tutorial`), the same for every project: opened as it is, never
    remembered on the Projects list, no job runner; read again when it is built anew."""
    from stainid import tutorial  # noqa: PLC0415

    found = tutorial.info()
    if found is None:
        raise UnknownProject(TUTORIAL)
    key = (str(tutorial.folder()), found.get("built"))
    with _LOCK:
        kept = _TUTORIAL.get("state")
        if kept is None or kept[0] != key:
            kept = (key, ProjectState(load_project(tutorial.folder())))
            _TUTORIAL["state"] = kept
        return kept[1]


def default_id() -> str | None:
    """The project requests without one use: the one opened last, else the one the server was started with."""
    if _LAST in _STATES:
        return _LAST
    start = Path(os.environ.get("STAINID_PROJECT", "."))
    return registry.project_id(start) if (start / "stainid.yaml").exists() else None


@contextmanager
def use_project(project_id: str | None) -> Iterator[None]:
    """Handle what runs inside as a request to this project (None: the project opened last)."""
    token = CURRENT.set(project_id)
    try:
        yield
    finally:
        CURRENT.reset(token)


def open_states() -> list[ProjectState]:
    with _LOCK:
        return list(_STATES.values())


def close_project(project_id: str) -> bool:
    """Let go of an open project whose steps have all ended (True), or keep it open while steps run (False)."""
    global _LAST
    with _LOCK:
        state = _STATES.get(project_id)
        runner = state.__dict__.get("jobs") if state is not None else None
        if runner is not None and runner.active():
            return False
        if runner is not None:
            runner.close()
        _STATES.pop(project_id, None)
        if _LAST == project_id:
            _LAST = None
        return True


def reset() -> None:
    """Close every open project (for tests)."""
    global _LAST
    with _LOCK:
        for state in _STATES.values():
            if "jobs" in state.__dict__:
                state.jobs.close()
        _STATES.clear()
        _LAST = None


# ---------------------------------------------------------------- the projects list

def _open_runner(root: Path):
    state = _STATES.get(registry.project_id(root))
    return state.__dict__.get("jobs") if state is not None else None


def _title(job) -> str:
    from stainid.workflows.steps import BY_ID

    return BY_ID[job.workflow].title if job.workflow in BY_ID else job.workflow


def project_status(root: Path) -> dict:
    """How far a project has got, cheaply (a few file checks and the newest job records): not set up, set up, steps
    running (and which), or results ready."""
    root = Path(root)
    if not (root / "stainid.yaml").exists():
        return {"state": "missing", "text": "Folder not found" if not root.exists() else "No stainid.yaml in this folder", "running": []}
    project = load_project(root)
    from stainid.jobs import queue

    mine = str(project.root.resolve())
    running = [_title(j) for j in list(queue.shared().jobs.values()) if j.status == "running" and j.project == mine]
    if running:
        return {"state": "running", "text": "Running: " + ", ".join(dict.fromkeys(running)), "running": running}
    if any((folder / "results_donor_region.csv").exists() for folder in (project.output("v2") / "measures", project.output("tables"))):
        return {"state": "results", "text": "Results ready", "running": []}
    needed = ("slides_table", "core_manifest", "tma_layout") if project.is_tma else ("image_list", "whole_core_manifest")
    if all(project.input(key).exists() for key in needed):
        return {"state": "set_up", "text": "Set up", "running": []}
    return {"state": "not_set_up", "text": "Not set up yet", "running": []}
