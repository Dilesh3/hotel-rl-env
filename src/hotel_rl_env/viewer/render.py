"""Render a display bundle into one self-contained HTML page.

The page is a fixed template plus inline CSS and JS shipped as package data; the bundle is
embedded as JSON in a `<script type="application/json">` tag. No network, no build step.
"""

from __future__ import annotations

import html
import importlib.resources
import json
import re

_PLACEHOLDERS = re.compile(r"/\*__CSS__\*/|/\*__JS__\*/|__BUNDLE__|__TITLE__")
# Inside a <script> element the HTML parser only looks for "</script"; escaping every <, > and &
# as JSON unicode escapes makes the embedded text inert, and json.loads restores it exactly.
_JSON_ESCAPES = str.maketrans({"<": "\\u003c", ">": "\\u003e", "&": "\\u0026"})


def _asset(name: str) -> str:
    return (importlib.resources.files("hotel_rl_env.viewer") / "assets" / name).read_text(
        encoding="utf-8"
    )


def bundle_json(bundle: dict) -> str:
    """The bundle as deterministic JSON that is safe to place inside a <script> element."""
    text = json.dumps(
        bundle, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return text.translate(_JSON_ESCAPES)


def render_html(bundle: dict) -> str:
    """The viewer page for `bundle` (from `build_bundle`); the same bundle gives the same bytes."""
    run = bundle["run"]
    who = run.get("model") or run.get("source")  # a run with no model is named by its source
    title = f"{run['scenario']} s{run['seed']}" + (f" · {who}" if who else "")
    values = {
        "/*__CSS__*/": _asset("viewer.css"),
        "/*__JS__*/": _asset("viewer.js"),
        "__BUNDLE__": bundle_json(bundle),
        "__TITLE__": html.escape(title),
    }
    # One pass, so text inserted for one placeholder is never scanned for another.
    return _PLACEHOLDERS.sub(lambda m: values[m.group(0)], _asset("viewer.html"))
