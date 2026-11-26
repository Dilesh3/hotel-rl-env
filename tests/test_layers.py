"""The package's layering: each module imports only from its own layer or earlier ones.

config/rng/currency/scenario_gen -> sim -> tools -> env -> episode/trajectory -> policies ->
scoring -> chat -> llm -> play/viewer -> cli. Every import counts, including lazy and
TYPE_CHECKING ones, so a cycle can't hide behind a deferred import.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "hotel_rl_env"
LAYERS: list[set[str]] = [
    {"config", "rng", "currency", "scenario_gen"},
    {"sim"},
    {"tools"},
    {"env"},
    {"episode", "trajectory"},
    {"policies"},
    {"scoring"},
    {"chat"},
    {"llm"},
    {"play", "viewer"},
    {"cli", "__init__", "__main__"},
]
RANK = {name: i for i, layer in enumerate(LAYERS) for name in layer}


def _top(module: str) -> str | None:
    """`hotel_rl_env.sim.engine` -> `sim`; None for other packages."""
    parts = module.split(".")
    if parts[0] != "hotel_rl_env":
        return None
    return parts[1] if len(parts) > 1 else "__init__"


def _imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module == "hotel_rl_env":
            # `from hotel_rl_env import x`: a submodule, or a name defined in __init__
            out.update(a.name if a.name in RANK else "__init__" for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.update(t for t in [_top(node.module)] if t)
        elif isinstance(node, ast.Import):
            out.update(t for a in node.names if (t := _top(a.name)))
    return out


MODULES = sorted(PACKAGE.rglob("*.py"))


def test_every_module_has_a_layer() -> None:
    tops = {p.relative_to(PACKAGE).parts[0].removesuffix(".py") for p in MODULES}
    assert tops <= set(RANK), f"no layer for {sorted(tops - set(RANK))}"


@pytest.mark.parametrize("path", MODULES, ids=lambda p: str(p.relative_to(PACKAGE)))
def test_imports_only_from_earlier_layers(path: Path) -> None:
    own = path.relative_to(PACKAGE).parts[0].removesuffix(".py")
    later = {t for t in _imports(path) if RANK[t] > RANK[own]}
    assert not later, f"{own} imports later layers {sorted(later)}"


@pytest.mark.parametrize("path", MODULES, ids=lambda p: str(p.relative_to(PACKAGE)))
def test_no_relative_imports(path: Path) -> None:
    """Relative imports would slip past the layer check above, so the package uses none."""
    tree = ast.parse(path.read_text())
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level > 0]
