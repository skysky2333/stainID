"""Project configuration: where inputs, models and outputs live for one study (a TMA study, an image set or a set of
whole slides; see `KINDS` and docs/project_kinds.md)."""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG_NAME = "stainid.yaml"
SUPPORTED_STAINS = {"NeuN": "neun", "6E10": "amyloid", "AT8": "tau"}
PRECISIONS = ("fp32", "tf32", "bf16")
# Sampled-field tables of projects analysed before whole-core analysis. Nothing makes them any more; where they exist
# they are read only because earlier labels, labelling sessions and training sets name their fields (…_S01).
LEGACY_INPUTS = ("field_manifest", "tile_manifest")
# What a project holds. A TMA study cuts cores out of slide scans with a TMA map; an image set is a folder of image tiles
# or regions, each linked to a donor; whole slides are scans whose tissue regions are tiled like whole cores. In the last
# two every image (or tissue region) plays the part of a core image, so every step from the stain thresholds on is the same.
KINDS = {"tma": "TMA study", "images": "Image set", "slides": "Whole slides"}
# Hugging Face caches always point at the project's own model folder, whatever the shell says (a shell-wide HF_HUB_CACHE,
# e.g. for LLMs, would otherwise win over HF_HOME and put project models in that cache)
HF_KEYS = ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "HF_ASSETS_CACHE")
ENVIRONMENT_KEYS = (*HF_KEYS, "CELLPOSE_LOCAL_MODELS_PATH", "STAINID_PLAQUE_CNN_DIR")  # set per project (`Project.environment`)

DEFAULTS: dict = {
    "name": "stainID project",
    "kind": "tma",
    "pixel_size_um": 0.2738,
    "field_context_px": 128,
    "stains": dict(SUPPORTED_STAINS),
    "tma": {"prefix": "TMA-", "rows": 5, "columns": 6},
    "groups": [],
    # The label classes people choose from, per stain (`stainid.labels.vocabulary`): a stain not listed uses the built-in
    # identity classes and subtypes. `subtype_wait_s`: how long after a class key a number key picks its type.
    # (The excluded areas, detection's and people's edits, always apply everywhere: `stainid.exclusions`.)
    "labels": {"classes": {}, "subtype_wait_s": 1.0},
    # How donor ids are written when the guided setup reads TMA maps and case sheets: plain numbers with at least `digits`
    # digits (698 -> 0698; 0 keeps them as typed), prefixed ones as <PREFIX>_<number with `prefixed_digits` digits> (JOG3 -> JOG_003).
    "donor_ids": {"digits": 4, "prefixed_digits": 3},
    # How the guided setup names a core's donor-region (sample_region_id) when no saved TMA map shows the project's own
    # naming: <plain_prefix or prefixed_prefix><donor_id>_<region name, or its code with region: code>. The default gives
    # 1673_frontal, as when the column is left empty; plain_prefix BRC_ with region code gives BRC_1673_FR and JOG_003_FR.
    "sample_region_ids": {"plain_prefix": "", "prefixed_prefix": "", "region": "name"},
    # Detection always runs on whole cores. The key stays for the code that reads it (the results page picks the
    # whole-core rows by it); an older value in stainid.yaml ("sampled_fields") is read and ignored (see `load_project`).
    "analysis": {"tiles": "whole_core"},
    # Written reports on the Results page, each under a tab of its own: Markdown files of the project, as
    # {tab, title, path} (path relative to the project folder; documents naming the same tab share it). See
    # `stainid.api.routes.reports`.
    "results": {"documents": []},
    # Probability a NeuN candidate or tau-neuron candidate needs to be counted. null keeps the cut-off stored in the model.
    # Random audits of accepted objects found many non-neurons at the model defaults (NeuN 0.5, AT8 0.4):
    # the study's object_acceptance_audit.md.
    "acceptance": {"neun": None, "tau": None},
    # Arithmetic of the deep models on CUDA (cpu always runs fp32): fp32, tf32 or bf16. Measured on an A100-class card:
    # Cellpose bf16 2.9 s/tile (about 1% of cells differ from fp32), tf32 3.8 s (fp32 masks cell for cell), fp32 10 s;
    # Segment Anything tf32 1.5x fp32 (median area change 0%), bf16 1.4x (0.14%), so tf32 is its better choice.
    "precision": {"cellpose": "bf16", "sam": "tf32"},
    # How the images of an image set or whole-slide project are read (`stainid.imaging.settings`): their own pixel size
    # (null: from each file or the image list), how they reach the models' scale (`pixel_size_um`): converted once when
    # the images are prepared ("on_import") or each time they are read ("on_the_fly"), and per stain its model family and
    # colours. A TMA study reads brown (DAB) slides at the analysis scale and ignores this section.
    "imaging": {"native_pixel_size_um": None, "rescale": "on_import", "stains": {}},
    # Model training (`stainid.training.train`): other stainID projects whose labels (and their candidates) every model
    # of this project is also fitted on, as training-only cases (folders, relative to this project or absolute; the
    # toggle on the Models page). They are never in the out-of-fold check or any analysis of this project.
    # `retired_sets`: label sets (session names; "reference" for the labels made outside sessions) a model no longer
    # learns from unless they are named: kept in the label log, left out when no session is chosen (`stainid train`
    # without --session, the Models page's Train dialog, which does not list them), still trained on when named.
    "training": {"extra_projects": [], "retired_sets": []},
    # The dataset package a project was made from (id, title, licence, citation, package folder); {} for your own data.
    "dataset": {},
    # Space the pictures the app makes for viewing (data/cache/) may take, in GB; the least recently used are deleted
    # beyond it and made again when needed (`stainid.disk_cache`). null: the server's --cache-limit, else 100 GB (a
    # project made from a dataset package starts with 20). A drive low on space takes from every project on it first.
    "cache_limit_gb": None,
    "inputs": {
        "image_list": "data/images.csv",
        "slides_dir": "data/slides",
        "slides_table": "data/slides.csv",
        "core_manifest": "data/core_manifest.csv",
        "core_images": "data/analysis/core_images.csv",
        "field_manifest": "data/analysis/cohort_systematic_tiles.csv",
        "tile_manifest": "data/analysis/cohort_primary_tiles.csv",
        "whole_core_manifest": "data/analysis/cohort_whole_core_tiles.csv",
        "calibration": "data/analysis/slide_dab_calibration.csv",
        "donor_metadata": "data/donor_metadata.csv",
        "tma_layout": "data/tma_layout.csv",
        "registration": "data/registration/all_triplets.csv",  # how each core's stain images line up (`stainid.registration.cores`)
    },
    "models": {
        # The detection models in use, one per stain family. "Use" on the Models page (`training.train.activate`) writes
        # the chosen bundle (data/models/trained/<stain>_<time>/bundle.joblib) here in stainid.yaml; until then these
        # paths do not exist and the page says "No model yet".
        "neun": "data/models/neun.joblib",
        "amyloid": "data/models/amyloid.joblib",
        "tau": "data/models/tau.joblib",
        "cellpose": "data/models/cellpose/cpsam_v2",
        "sam": "data/models/sam/sam_vit_b_01ec64.pth",
        "plaque_cnn_dir": "data/models/plaque_cnn",
        "huggingface_home": "data/models/foundation/hf",
    },
    "outputs": {
        "qc": "data/qc",
        "nuclei": "data/analysis/tile_nuclei",
        "v2": "data/analysis/v2",  # the v2 detection stages and the candidate store (`stainid.v2`, `stainid.candidates`)
        "tables": "data/analysis",
        "reviews": "data/annotations",
        "trained_models": "data/models/trained",
        "jobs": "data/jobs",
    },
}


def stored_path(root: Path | str, path: Path | str) -> str:
    """How a table (or stainid.yaml) keeps a file's path: relative to the project folder `root` whenever the file and the
    project share a folder below the filesystem root (`/data/alzh/scans/x.vsi` for a project in `/data/alzh/study` is
    `../scans/x.vsi`), so the project can be moved together with its scans; else absolute (`/scans/x.vsi` for a project
    in `/home/me/study`, or a file on another drive). A relative path is kept as it is (it is relative to the project
    already)."""
    path = Path(path)
    if not path.is_absolute():
        return str(path)
    try:
        common = Path(os.path.commonpath([Path(root), path]))
    except ValueError:  # another drive letter
        return str(path)
    if common.parent == common or _device(path) != _device(Path(root)):  # only the root in common, or another drive
        return str(path)
    return Path(os.path.relpath(path, root)).as_posix()


def _device(path: Path) -> int | None:
    """The filesystem a path is on (that of its nearest existing folder): two drives mounted side by side
    (`/media/me/a`, `/media/me/b`) share a folder but must not be tied together by `../../b/...`."""
    for folder in (path, *path.parents):
        try:
            return os.stat(folder).st_dev
        except OSError:
            continue
    return None


def located_path(root: Path | str, stored: Path | str) -> Path:
    """A path as a table keeps it, as a full path: an absolute one as it is, a relative one taken from the project folder
    `root` with `..` folded in (`stored_path` turned back)."""
    path = Path(stored)
    return path if path.is_absolute() else Path(os.path.normpath(Path(root) / path))


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def _diff(config: dict, base: dict) -> dict:
    out = {}
    for key, value in config.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            nested = _diff(value, base[key])
            if nested:
                out[key] = nested
        elif base.get(key) != value:
            out[key] = value
    return out


@dataclass(frozen=True)
class Project:
    root: Path
    config: dict

    @property
    def name(self) -> str:
        return self.config["name"]

    @property
    def pixel_size_um(self) -> float:
        return float(self.config["pixel_size_um"])

    @property
    def context_px(self) -> int:
        return int(self.config["field_context_px"])

    @property
    def kind(self) -> str:
        kind = str(self.config.get("kind") or "tma")
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")
        return kind

    @property
    def is_tma(self) -> bool:
        return self.kind == "tma"

    @property
    def stains(self) -> dict[str, str]:
        return dict(self.config["stains"])

    @property
    def tma_prefix(self) -> str:
        return str(self.config["tma"]["prefix"])

    @property
    def config_file(self) -> Path:
        return self.root / CONFIG_NAME

    @property
    def is_configured(self) -> bool:
        return self.config_file.exists()

    def precision(self, model: str) -> str:
        value = self.config["precision"][model]
        if value not in PRECISIONS:
            raise ValueError(f"precision.{model} must be one of {', '.join(PRECISIONS)}, not {value!r}")
        return value

    def analysis_tiles(self) -> Path:
        """The tiles detection runs on: every tissue tile of each core."""
        return self.input("whole_core_manifest")

    def retired_label_sets(self) -> set[str]:
        """Label sets models no longer learn from by default (`training.retired_sets`)."""
        return {str(name) for name in (self.config["training"].get("retired_sets") or [])}

    def acceptance(self, model: str, bundle: dict) -> float:
        """The probability cut-off for counting an object: the project setting if given, else the model's own."""
        value = self.config["acceptance"].get(model)
        if value is not None:
            return float(value)
        return float(bundle["context_threshold"] if model == "neun" else bundle["probability_threshold"])

    def resolve(self, section: str, key: str) -> Path:
        """A configured path, relative ones taken from the project folder; `..` is folded in (`stainID/../scans` is
        `scans`), so the same file always has the same name, e.g. in the slides table and in a folder listing."""
        return self.locate(self.config[section][key])

    def input(self, key: str) -> Path:
        return self.resolve("inputs", key)

    def model(self, key: str) -> Path:
        return self.resolve("models", key)

    def output(self, key: str) -> Path:
        return self.resolve("outputs", key)

    def relative(self, path: Path | str) -> str:
        """A path as tables and stainid.yaml keep it (`stored_path`): relative to the project folder unless the file
        shares no folder with it below the filesystem root."""
        return stored_path(self.root, path)

    def locate(self, stored: Path | str) -> Path:
        """A path as a table keeps it, as a full path (`located_path`)."""
        return located_path(self.root, stored)

    def tma_name(self, tma: str) -> str:
        return f"{self.tma_prefix}{tma}"

    def environment(self) -> dict[str, str]:
        """Where third-party model caches look for this project's models (offline, reproducible)."""
        home = self.model("huggingface_home")
        return {"HF_HOME": str(home), "HF_HUB_CACHE": str(home / "hub"), "HUGGINGFACE_HUB_CACHE": str(home / "hub"),
                "TRANSFORMERS_CACHE": str(home / "hub"), "HF_ASSETS_CACHE": str(home / "assets"), "HF_HUB_OFFLINE": "1",
                "CELLPOSE_LOCAL_MODELS_PATH": str(self.model("cellpose").parent), "STAINID_PLAQUE_CNN_DIR": str(self.model("plaque_cnn_dir"))}

    def apply_environment(self) -> None:
        """Point third-party model caches at the project's model folder, unless the environment already says otherwise."""
        for key, value in self.environment().items():
            if key in HF_KEYS:
                os.environ[key] = value  # always the project's models, never a shell-wide cache
            else:
                os.environ.setdefault(key, value)


def load_project(path: Path | str | None = None) -> Project:
    """Load `stainid.yaml` from `path`, $STAINID_PROJECT, or the current directory; missing keys use DEFAULTS."""
    candidate = Path(path or os.environ.get("STAINID_PROJECT", "."))
    config_file = candidate / CONFIG_NAME if candidate.is_dir() else candidate
    root = config_file.parent.resolve()
    override = yaml.safe_load(config_file.read_text()) if config_file.exists() else {}
    config = _merge(DEFAULTS, override or {})
    config["analysis"] = dict(DEFAULTS["analysis"])
    return Project(root=root, config=config)


def save_project(project: Project, changes: dict) -> Project:
    """Merge `changes` into the project's configuration and write only the values that differ from DEFAULTS."""
    config = _merge(project.config, changes)
    project.root.mkdir(parents=True, exist_ok=True)
    project.config_file.write_text(yaml.safe_dump(_diff(config, DEFAULTS) or {"name": config["name"]}, sort_keys=False))
    return Project(root=project.root, config=config)


def write_default_config(directory: Path) -> Path:
    target = Path(directory) / CONFIG_NAME
    if target.exists():
        raise FileExistsError(target)
    target.write_text(yaml.safe_dump(DEFAULTS, sort_keys=False))
    return target
