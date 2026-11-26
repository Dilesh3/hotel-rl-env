"""The Python examples in the docs run as written (a stale example fails here)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ["README.md"]


def _blocks(doc: str) -> list[str]:
    return re.findall(r"```python\n(.*?)```", (ROOT / doc).read_text(), flags=re.S)


@pytest.mark.parametrize("doc", DOCS)
def test_python_examples_run(doc: str, capsys: pytest.CaptureFixture[str]) -> None:
    blocks = _blocks(doc)
    assert blocks, f"{doc} has no python examples"
    for code in blocks:
        exec(compile(code, doc, "exec"), {"__name__": "docs_example"})
