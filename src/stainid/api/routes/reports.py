"""Written reports on the Results page: Markdown documents of the project, each under a tab of its own next to the
plots and tables. stainid.yaml lists them; documents that name the same tab share it, with a picker between them:

    results:
      documents:
      - {tab: Report, title: Where the study stands, path: docs/study_report.md}
      - {tab: Report, title: Full write-up, path: docs/current_results.md}
      - {tab: mtDNA, title: mtDNA copy number, path: docs/mtdna_results.md}

A document is rendered here (CommonMark with tables, raw HTML shown as text). Its relative links and pictures are taken
from the document's own folder and kept only inside the project: a picture or file becomes `stainid-file:<path>` (the
page loads it through /api/download), another listed document `stainid-doc:<id>[#heading]` (the page opens it); a link
that leaves the project, or names nothing, is shown as plain text. Headings get GitHub-style ids, and the second- and
third-level ones make the table of contents.
"""
from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

from fastapi import APIRouter, HTTPException

from stainid.api.state import get_state

router = APIRouter(tags=["reports"])
DEFAULT_TAB = "Report"
FILE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".pdf", ".csv", ".tsv", ".txt", ".md", ".xlsx", ".json"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}
EXTERNAL = {"http", "https", "mailto"}


def _listed() -> list[dict]:
    """The documents stainid.yaml lists under `results.documents`, in order; `id` is the position in that list."""
    project = get_state().project
    entries = (project.config.get("results") or {}).get("documents") or []
    out = []
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict) or not entry.get("path"):
            continue
        file = project.locate(str(entry["path"]))
        out.append({"id": i, "tab": str(entry.get("tab") or DEFAULT_TAB), "title": str(entry.get("title") or file.stem),
                    "path": project.relative(file), "file": file})
    return out


@router.get("/results/documents")
def documents() -> list[dict]:
    out = []
    for doc in _listed():
        file = doc.pop("file")
        doc |= {"exists": file.is_file(), "modified": file.stat().st_mtime if file.is_file() else None}
        out.append(doc)
    return out


@router.get("/results/documents/{doc_id}")
def document(doc_id: int) -> dict:
    listed = _listed()
    doc = next((d for d in listed if d["id"] == doc_id), None)
    if doc is None:
        raise HTTPException(404, "no such report")
    file = doc["file"]
    if not file.is_file():
        raise HTTPException(404, f"{doc['path']} does not exist yet")
    root = get_state().root.resolve()
    known = {d["file"].resolve(): d["id"] for d in listed}
    html, toc = render(file.read_text(encoding="utf-8"), file.parent.resolve(), root, known)
    return {k: v for k, v in doc.items() if k != "file"} | {"modified": file.stat().st_mtime, "html": html, "toc": toc}


def slug(text: str, seen: dict[str, int]) -> str:
    """A heading's id as GitHub makes it: lower case, punctuation dropped, spaces as hyphens, repeats numbered."""
    base = re.sub(r"[^\w\- ]", "", text.strip().lower()).replace(" ", "-")
    count = seen.get(base, 0)
    seen[base] = count + 1
    return base if count == 0 else f"{base}-{count}"


def target(href: str, folder: Path, root: Path, known: dict[Path, int], image: bool = False) -> str | None:
    """Where a link or picture of a document points, as the page uses it (see the module docstring); None: nowhere."""
    if not href:
        return None
    if href.startswith("#"):
        return href
    parts = urlsplit(href)
    if parts.scheme:
        return href if parts.scheme in EXTERNAL and not image else None
    path = (folder / unquote(parts.path)).resolve()
    if root not in path.parents or not path.is_file():
        return None
    if path in known and not image:
        return f"stainid-doc:{known[path]}" + (f"#{parts.fragment}" if parts.fragment else "")
    if path.suffix.lower() not in (IMAGE_SUFFIXES if image else FILE_SUFFIXES):
        return None
    return f"stainid-file:{path.relative_to(root).as_posix()}"


def render(text: str, folder: Path, root: Path, known: dict[Path, int]) -> tuple[str, list[dict]]:
    from markdown_it import MarkdownIt  # noqa: PLC0415 (the app extra)

    md = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"])
    tokens = md.parse(text)
    toc, seen = [], {}
    for i, token in enumerate(tokens):
        if token.type == "heading_open":
            words = "".join(c.content for c in (tokens[i + 1].children or []) if c.type in ("text", "code_inline"))
            anchor = slug(words, seen)
            token.attrSet("id", anchor)
            if token.tag in ("h2", "h3"):
                toc.append({"level": int(token.tag[1]), "text": words, "id": anchor})
        for child in token.children or []:
            if child.type == "image":
                where = target(str(child.attrGet("src") or ""), folder, root, known, image=True)
                child.attrSet("src", where or "")
                child.attrSet("loading", "lazy")
            elif child.type == "link_open":
                where = target(str(child.attrGet("href") or ""), folder, root, known)
                if where is None:
                    child.attrs.pop("href", None)
                    child.attrSet("class", "report-dead-link")
                else:
                    child.attrSet("href", where)
                    if urlsplit(where).scheme in EXTERNAL:
                        child.attrSet("target", "_blank")
                        child.attrSet("rel", "noopener noreferrer")
    return md.renderer.render(tokens, md.options, {}), toc
