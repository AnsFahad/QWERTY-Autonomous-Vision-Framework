"""Demo web UI: static files, security headers and no unsafe DOM use. The browser check runs separately."""

from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient

from qwerty.api import server
from qwerty.api.server import create_app

STATIC = Path(server.__file__).parent / "static"


def client(tmp_path, token=None):
    return TestClient(create_app(runner=lambda *a, **k: None, runs_dir=tmp_path / "runs", token=token),
                      base_url="http://127.0.0.1:8000")


def test_index_served_with_security_headers(tmp_path):
    with client(tmp_path) as c:
        r = c.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    csp = r.headers["content-security-policy"]
    assert "default-src 'self'" in csp and "script-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert "img-src 'self' blob:" in csp and "unsafe" not in csp
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["referrer-policy"] == "no-referrer"


def test_security_headers_on_refusals_too(tmp_path):
    with client(tmp_path, token="t") as c:
        for r in (c.get("/jobs/x"), c.get("/static/nope.js")):
            assert "content-security-policy" in r.headers and r.headers["x-content-type-options"] == "nosniff"


def test_index_needs_no_token_but_api_does(tmp_path):
    with client(tmp_path, token="t") as c:
        assert c.get("/").status_code == 200
        assert c.get("/static/app.js").status_code == 200
        assert c.get("/jobs/x").status_code == 401
        assert c.post("/").status_code == 401  # only reading the page is open
        assert c.get("/openapi.json").status_code == 401


def test_static_js_and_css_served(tmp_path):
    with client(tmp_path) as c:
        js, css, icon = c.get("/static/app.js"), c.get("/static/app.css"), c.get("/static/favicon.svg")
    assert js.status_code == 200 and "javascript" in js.headers["content-type"]
    assert css.status_code == 200 and css.headers["content-type"].startswith("text/css")
    assert icon.status_code == 200


def test_no_unsafe_dom_or_inline_code():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function",
                   "localStorage"):
        assert banned not in js, banned
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert all(" src=" in tag for tag in re.findall(r"<script[^>]*>", html))
    assert not re.search(r"<script[^>]*>\s*[^<\s]", html)
    assert not re.search(r"\son\w+\s*=", html) and "style=" not in html and "<style" not in html
    assert not re.search(r"(src|href)=[\"'](https?:)?//", html)  # no CDN


def test_static_traversal_blocked(tmp_path):
    with client(tmp_path) as c:
        for path in ("/static/..%2Fserver.py", "/static/..%5Cserver.py", "/static/%2E%2E/server.py"):
            assert c.get(path).status_code == 404, path


def test_run_warnings_are_shown_as_text():
    static = Path(server.__file__).parent / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    js = (static / "app.js").read_text(encoding="utf-8")
    assert 'id="warnings"' in html
    assert "job.warnings" in js and "showWarnings" in js


def test_page_can_keep_alarms_the_vlm_rejects():
    static = Path(server.__file__).parent / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    js = (static / "app.js").read_text(encoding="utf-8")
    assert re.search(r'<input[^>]*type="checkbox"[^>]*name="keep_rejected"|<input[^>]*name="keep_rejected"[^>]*type="checkbox"', html)
    assert "keep_rejected" in js and ".checked" in js


def test_page_labels_an_alarm_the_vlm_rejected_instead_of_calling_it_verified():
    static = Path(server.__file__).parent / "static"
    js = (static / "app.js").read_text(encoding="utf-8")
    html = (static / "index.html").read_text(encoding="utf-8")
    assert "is_anomaly" in js and "VLM disagrees" in js
    assert "VLM disagrees" in html and "marked unverified" not in html


def test_page_and_its_files_are_revalidated_so_updates_show_at_once(tmp_path):
    with client(tmp_path) as c:
        for path in ("/", "/static/app.js", "/static/app.css"):
            r = c.get(path)
            assert r.headers["cache-control"] == "no-cache", path
            assert r.headers.get("etag") or r.headers.get("last-modified"), path  # so a repeat visit is a cheap 304
