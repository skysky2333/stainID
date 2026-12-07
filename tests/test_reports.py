"""The written reports of the Results page (`stainid.api.routes.reports`)."""
from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("markdown_it")

from fastapi.testclient import TestClient  # noqa: E402

from stainid.api import state  # noqa: E402
from stainid.api.app import create_app  # noqa: E402
from stainid.project import load_project, save_project  # noqa: E402

REPORT = """# Where we are

Text with a [second report](more.md#the-details), a [table](../data/table.csv), a [page](https://example.org),
a [link out of the project](../../outside.md) and <b>raw html</b>.

![Figure](../figures/fig.png)

## First part
| a | b |
|---|---|
| 1 | 2 |

## First part
### Nested, with `code`
"""


@pytest.fixture()
def client(synthetic_project, monkeypatch):
    monkeypatch.chdir(synthetic_project)
    (synthetic_project / "docs").mkdir()
    (synthetic_project / "docs" / "report.md").write_text(REPORT)
    (synthetic_project / "docs" / "more.md").write_text("# More\n\n## The details\n")
    (synthetic_project / "figures").mkdir()
    (synthetic_project / "figures" / "fig.png").write_bytes(b"\x89PNG")
    (synthetic_project / "data").mkdir(exist_ok=True)
    (synthetic_project / "data" / "table.csv").write_text("a,b\n1,2\n")
    save_project(load_project(synthetic_project), {"results": {"documents": [
        {"tab": "Report", "title": "Summary", "path": "docs/report.md"},
        {"tab": "Report", "title": "Details", "path": "docs/more.md"},
        {"tab": "mtDNA", "path": "docs/missing.md"}]}})
    state.reset()
    admin = TestClient(create_app(), client=("127.0.0.1", 50000))
    assert admin.post("/api/session/admin", json={"password": "admin"}).status_code == 200
    yield admin
    state.reset()


def test_documents_are_listed_by_tab(client):
    listed = client.get("/api/results/documents").json()
    assert [(d["id"], d["tab"], d["title"], d["exists"]) for d in listed] == [
        (0, "Report", "Summary", True), (1, "Report", "Details", True), (2, "mtDNA", "missing", False)]
    assert listed[0]["path"] == "docs/report.md"


def test_document_is_rendered_with_project_links(client):
    doc = client.get("/api/results/documents/0").json()
    html = doc["html"]
    assert 'href="stainid-doc:1#the-details"' in html  # another listed report
    assert 'href="stainid-file:data/table.csv"' in html and 'src="stainid-file:figures/fig.png"' in html
    assert 'href="https://example.org" target="_blank"' in html
    assert 'class="report-dead-link"' in html and "outside.md" not in html  # leaves the project: plain text
    assert "&lt;b&gt;raw html&lt;/b&gt;" in html and "<b>" not in html
    assert "<table>" in html
    assert [(t["level"], t["id"]) for t in doc["toc"]] == [(2, "first-part"), (2, "first-part-1"), (3, "nested-with-code")]
    assert client.get("/api/results/documents/2").status_code == 404
    assert client.get("/api/results/documents/9").status_code == 404


def test_no_documents_by_default(synthetic_project, monkeypatch):
    monkeypatch.chdir(synthetic_project)
    state.reset()
    admin = TestClient(create_app(), client=("127.0.0.1", 50000))
    assert admin.post("/api/session/admin", json={"password": "admin"}).status_code == 200
    assert admin.get("/api/results/documents").json() == []
    state.reset()
