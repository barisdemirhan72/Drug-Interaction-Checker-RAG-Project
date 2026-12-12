import re
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app

WEB = Path(__file__).resolve().parent.parent / "web"


def client(settings):
    return TestClient(create_app(settings, llm_client=None))


def test_home_page_has_the_expected_controls_and_disclaimer(settings):
    r = client(settings).get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    html = r.text
    for element_id in ("form", "drug-input", "chips", "question", "submit", "results", "status"):
        assert f'id="{element_id}"' in html
    assert "Not medical advice" in html and "does not mean a combination is safe" in html


def test_ui_has_no_inline_scripts_or_styles(settings):
    """A strict Content-Security-Policy only works if everything is in separate files."""
    html = client(settings).get("/").text
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", html)   # every <script> has a src
    assert "<style" not in html and not re.search(r"\sstyle=", html)
    assert not re.search(r"\son(click|load|error)=", html)


def test_security_headers_on_ui_but_not_on_docs(settings):
    c = client(settings)
    home = c.get("/")
    assert "default-src 'self'" in home.headers["content-security-policy"]
    assert home.headers["x-content-type-options"] == "nosniff"
    assert "content-security-policy" in c.get("/static/app.js").headers
    docs = c.get("/docs")
    assert docs.status_code == 200 and "content-security-policy" not in docs.headers  # CDN assets
    assert docs.headers["x-content-type-options"] == "nosniff"


def test_static_assets_are_served(settings):
    c = client(settings)
    assert c.get("/static/app.js").status_code == 200
    assert "javascript" in c.get("/static/app.js").headers["content-type"]
    assert c.get("/static/style.css").status_code == 200
    assert c.get("/static/favicon.svg").status_code == 200

def test_front_end_highlights_with_mark_elements_not_html():
    js = (WEB / "app.js").read_text(encoding="utf-8")
    assert 'el("mark"' in js and "highlightNodes" in js
    
def test_front_end_never_uses_innerhtml():
    """Label text and AI output must only be inserted as text (XSS safety)."""
    js = (WEB / "app.js").read_text(encoding="utf-8")
    assert "innerHTML" not in js and "outerHTML" not in js and "insertAdjacentHTML" not in js
    assert "eval(" not in js and "document.write" not in js
