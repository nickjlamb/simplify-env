"""Each notebook builder rebuilds its committed notebook, byte for byte.

The registered runs used the notebooks as committed. This test guards them:
if a builder or a notebook is edited without the other, it fails.
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

BUILDERS = [
    ("train/build_pilot_notebook.py", "train/pilot_run.ipynb"),
    ("train/build_registered_notebook.py", "train/registered_run.ipynb"),
    ("eval/build_heldout_notebook.py", "eval/heldout_run.ipynb"),
]


@pytest.mark.parametrize("builder, notebook", BUILDERS)
def test_builder_rebuilds_the_committed_notebook(builder, notebook, tmp_path):
    rebuilt = tmp_path / "rebuilt.ipynb"
    subprocess.run([sys.executable, builder, str(rebuilt)], cwd=ROOT, check=True, capture_output=True)
    assert rebuilt.read_bytes() == (ROOT / notebook).read_bytes()
