"""Core images of image-set and whole-slide projects: each image (or tissue region of a slide) as the analysis-scale,
brown-on-blue picture every step reads, made from the lab's own file without copying it.

An image that is already at the analysis scale and in DAB is used where it lies (its path goes straight into the core
image table). Any other becomes a small *link* file, `data/images/links/<id>.json`, saying how to make the picture: the
source file (kept relative to the project folder, `stainid.project.stored_path`), the box on it (level-0 pixels), the
enlargement to the analysis scale and the colour recipe
(`stainid.imaging.chromogens`). Every step opens core images with `open_image` / `read_bgr`, which make the picture from
a link. With `imaging.rescale: on_import` the picture is kept as a cache file (kind `images`, through
`stainid.disk_cache`, written only by `_kept_picture`): made again whenever it is missing (the cache may delete it to
stay within its size limit) or older than its link. With `on_the_fly` it is made every time it is read and nothing is
stored. The link files are study data, not cache; source files are never changed or copied.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from stainid import disk_cache
from stainid.imaging.chromogens import Recipe, to_analysis_rgb
from stainid.project import located_path, stored_path

Image.MAX_IMAGE_PIXELS = None
LINKS = Path("data") / "images" / "links"
KIND = "images"  # in disk_cache.KINDS
_LOCKS: dict[str, threading.Lock] = {}
_GUARD = threading.Lock()
SLIDE_GLASS_PX = 4096  # a whole slide's glass is measured on a picture this size (the longer side)
_SLIDE_GLASS: dict[tuple, float | str | None] = {}  # (source, its time, recipe) -> the slide's glass darkness, or "own"


def is_link(path: Path | str) -> bool:
    return str(path).endswith(".json")


def link_path(root: Path, image_id: str) -> Path:
    return Path(root) / LINKS / f"{safe_name(image_id)}.json"


def safe_name(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(text))


def write_link(path: Path, source: Path | str, box: tuple[int, int, int, int], scale: float, recipe: Recipe, keep: bool,
               size: tuple[int, int]) -> Path:
    """Say how a core image is made; `size` is the picture's (width, height) at the analysis scale; `keep`: keep the
    picture once made (on_import) instead of making it at every read (on_the_fly). The source is written relative to
    the project folder; a link that already says the same (its source written in full, as links were before) is left
    as it is."""
    root = project_root(path)
    data = {"stainid_core_image": 1, "source": stored_path(root, located_path(root, source)), "box": [int(v) for v in box], "scale": float(scale),
            "recipe": recipe.as_dict(), "keep_picture": bool(keep), "width_px": int(size[0]), "height_px": int(size[1])}
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=1)
    # unchanged links keep their time (stage 2 and the kept picture go by it), so their outputs and pictures stay fresh
    old = path.read_text() if path.exists() else None
    if old != text and (old is None or _meaning(old, root) != _meaning(text, root)):
        path.write_text(text)
    return path


def _meaning(text: str, root: Path) -> dict | None:
    """What a link's text says, its source in full."""
    try:
        data = json.loads(text)
    except ValueError:
        return None
    return {**data, "source": str(located_path(root, data["source"]))} if data.get("source") else data


def read_link(path: Path) -> dict:
    """What a link says, its source in full (a relative one taken from the project folder the link is in)."""
    data = json.loads(Path(path).read_text())
    if not data.get("stainid_core_image"):
        raise ValueError(f"{path} is not a stainID core image link")
    return {**data, "source": str(located_path(project_root(path), data["source"]))} if data.get("source") else data


def project_root(link: Path) -> Path:
    """The project a link belongs to (links live in `<project>/data/images/links`)."""
    return Path(link).resolve().parents[3]


def render(link: Path, reduce: int = 1) -> np.ndarray:
    """The analysis picture of a link (RGB); with `reduce`, that picture `reduce` times smaller, read from the source at
    that scale (a slide's pyramid level) and converted in colour at that size: a quick look at a whole-slide region (its
    tissue, a preview) without reading and unmixing every pixel."""
    from stainid.imaging.sources import open_source

    data = read_link(link)
    source = open_source(data["source"])
    rgb = source.region(tuple(data["box"]), float(data["scale"]) / reduce)
    width, height = max(1, int(data["width_px"]) // reduce), max(1, int(data["height_px"]) // reduce)
    if (rgb.shape[1], rgb.shape[0]) != (width, height):
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    return to_analysis_rgb(rgb, Recipe.from_dict(data["recipe"]))


def _kept_picture(link: Path) -> Path | None:
    """The kept picture of an on-import link, made now if it is missing or older than the link; None for on-the-fly
    links. The only place that writes this cache."""
    if not read_link(link).get("keep_picture"):
        return None
    target = disk_cache.path(project_root(link), KIND, f"{Path(link).stem}.png")
    with _GUARD:
        lock = _LOCKS.setdefault(str(target), threading.Lock())
    with lock:
        if not _fresh(target, link):
            ok, encoded = cv2.imencode(".png", cv2.cvtColor(render(link), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise OSError(f"could not encode {target.name}")
            disk_cache.write(target, encoded.tobytes())
        else:
            disk_cache.used(target)
    return target


def _fresh(picture: Path, link: Path) -> bool:
    try:
        return picture.stat().st_mtime_ns >= Path(link).stat().st_mtime_ns
    except FileNotFoundError:
        return False


def prepare(link: Path) -> None:
    """Make (or refresh) the kept picture of an on-import link now, so later steps open it at once."""
    _kept_picture(link)


def _from_kept(link: Path, read):
    """`read(path)` of the kept picture; made again if the cache removed it in between (None for on-the-fly links)."""
    for attempt in (1, 2):
        kept = _kept_picture(link)
        if kept is None:
            return None
        try:
            return read(kept)
        except FileNotFoundError:
            if attempt == 2:
                raise
    return None


def open_image(path: Path | str) -> Image.Image:
    """A core image as a PIL image: the file itself, or the picture a link makes (use as `with open_image(p) as image`)."""
    path = Path(path)
    if not is_link(path):
        return Image.open(path)
    image = _from_kept(path, Image.open)
    return image if image is not None else Image.fromarray(render(path))


def glass_darkness(path: Path | str, image: Image.Image) -> float | None:
    """How dark the bare glass is for the core image at `path` (`image`: it, opened): for a region of a whole slide (a
    link to part of its source) that of the slide's own glass (`tissue.slide_glass_darkness`, measured once per slide),
    as a region cut down to its tissue has little glass at its edge; for any other core image its own outer edge
    (`tissue.core_glass_darkness`)."""
    from stainid.imaging.sources import open_source
    from stainid.imaging.tissue import core_glass_darkness, slide_glass_darkness

    path = Path(path)
    if not is_link(path):
        return core_glass_darkness(image)
    data = read_link(path)
    source_path = Path(data["source"])
    key = (str(source_path), source_path.stat().st_mtime_ns, json.dumps(data["recipe"], sort_keys=True))
    with _GUARD:
        known = _SLIDE_GLASS.get(key, "unknown")
    if known == "unknown":
        source = open_source(source_path)
        if [int(v) for v in data["box"]] == [0, 0, source.width, source.height]:
            known = "own"  # the whole image, not a region of a slide
        else:
            thumb, _ = source.thumbnail(SLIDE_GLASS_PX)
            known = slide_glass_darkness(to_analysis_rgb(thumb, Recipe.from_dict(data["recipe"])))
        with _GUARD:
            _SLIDE_GLASS[key] = known
    return core_glass_darkness(image) if known == "own" else known


def _imread(flag: int):
    def read(path: Path) -> np.ndarray:
        bgr = cv2.imread(str(path), flag)
        if bgr is None and not path.exists():
            raise FileNotFoundError(path)
        return bgr
    return read


def read_bgr(path: Path | str, flag: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """A core image as OpenCV reads it (BGR; `flag` may ask for a reduced decode); None if it cannot be read."""
    path = Path(path)
    if not is_link(path):
        return cv2.imread(str(path), flag)
    bgr = _from_kept(path, _imread(flag))
    if bgr is not None:
        return bgr
    reduce = {cv2.IMREAD_REDUCED_COLOR_2: 2, cv2.IMREAD_REDUCED_COLOR_4: 4, cv2.IMREAD_REDUCED_COLOR_8: 8}.get(flag, 1)
    return cv2.cvtColor(render(path, reduce), cv2.COLOR_RGB2BGR)  # a reduced read is made at its own size (whole-slide regions)


def context_crop(image: Image.Image, x: int, y: int, width: int, height: int, context_px: int) -> tuple[np.ndarray, tuple[slice, slice]]:
    """A tile's picture with `context_px` of margin on each side (less at the image's edge), as RGB, and where the tile
    itself lies in it (rows, columns)."""
    x0 = max(0, x - context_px)
    y0 = max(0, y - context_px)
    x1 = min(image.width, x + width + context_px)
    y1 = min(image.height, y + height + context_px)
    rgb = np.asarray(image.crop((x0, y0, x1, y1)).convert("RGB"))
    inner = (slice(y - y0, y - y0 + height), slice(x - x0, x - x0 + width))
    return rgb, inner
