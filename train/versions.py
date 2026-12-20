"""The pinned versions for the registered runs, read from pyproject.toml.

    pins()                         the table [tool.simplify-env.colab]
    problems(installed, pins())    what differs; empty means all as pinned

Pure Python, so it is tested without a GPU.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def pins(path: Path = ROOT / "pyproject.toml") -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))["tool"]["simplify-env"]["colab"]


def install_list(table: dict) -> list[str]:
    """What to hand to pip: "name==version" for each pinned library."""
    return [f"{name}=={number}" for name, number in table["install"].items()]


def problems(installed: dict[str, str], table: dict) -> list[str]:
    """One line for each library whose installed version is not the pinned one.

    A build tag after "+" is ignored, so torch "2.14.1+cu130" matches "2.14.1".
    """
    found = []
    for name, wanted in {**table["install"], **table["expect"]}.items():
        have = installed.get(name)
        if have is None or have.split("+")[0] != wanted:
            found.append(f"{name}: pinned {wanted}, installed {have}")
    return found
