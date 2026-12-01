"""Every committed sweep expands."""

import shutil
from pathlib import Path

import pytest
import yaml

from conftest import REPO
from edge_speech import evaluate
from edge_speech.config import SELECTED_LANGUAGES_FILE

CONFIGS = REPO / "configs"
SWEEPS = sorted((CONFIGS / "sweeps").glob("*.yaml"))


@pytest.fixture(scope="module")
def registry_dir(tmp_path_factory) -> Path:
    # `languages: selected` needs configs/languages_selected.yaml, which scripts/check_languages.py
    # writes once data is downloaded. Until then, dry-run against every language.
    if (CONFIGS / SELECTED_LANGUAGES_FILE).is_file():
        return CONFIGS
    registry = tmp_path_factory.mktemp("configs")
    for name in ("languages.yaml", "backends.yaml", "datasets.yaml"):
        shutil.copy(CONFIGS / name, registry / name)
    languages = list(yaml.safe_load((CONFIGS / "languages.yaml").read_text()))
    (registry / SELECTED_LANGUAGES_FILE).write_text(yaml.safe_dump({"selected": languages}))
    return registry


@pytest.mark.parametrize("sweep", SWEEPS, ids=lambda path: path.stem)
def test_sweep_dry_run(sweep: Path, registry_dir: Path) -> None:
    assert evaluate.main(["--sweep", str(sweep), "--registry-dir", str(registry_dir), "--dry-run"]) == 0
