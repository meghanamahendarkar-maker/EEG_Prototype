"""After vite build --mode offline, embed the compiled assets in one offline HTML."""

from pathlib import Path
import re

root = Path("apps/web/offline")
html = (root / "index.html").read_text()


def script(match):
    js = (root / match[1]).read_text().replace("</script", "<\\/script")
    return '<script type="module">' + js + "</script>"


def style(match):
    return "<style>" + (root / match[1]).read_text() + "</style>"


html = re.sub(r'<script[^>]*src="([^"]+)"[^>]*></script>', script, html)
html = re.sub(r'<link[^>]*href="([^"]+\.css)"[^>]*>', style, html)
Path("Neurofield-Demo.html").write_text(html)
