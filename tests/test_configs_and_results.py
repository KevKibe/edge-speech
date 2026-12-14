"""Every committed sweep expands."""

from pathlib import Path

import pytest

from conftest import REPO
from edge_speech import evaluate

CONFIGS = REPO / "configs"
SWEEPS = sorted((CONFIGS / "sweeps").glob("*.yaml"))


@pytest.mark.parametrize("sweep", SWEEPS, ids=lambda path: path.stem)
def test_sweep_dry_run(sweep: Path) -> None:
    assert evaluate.main(["--sweep", str(sweep), "--registry-dir", str(CONFIGS), "--dry-run"]) == 0
