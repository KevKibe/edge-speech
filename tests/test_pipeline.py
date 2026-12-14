"""End to end on a tiny Common Voice fixture (tests/data/cv27): language check, evaluation with
both runners and two quant levels, resume, and analysis. Uses the real crispasr build and real
omniASR-CTC-300M GGUFs."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from conftest import CRISP_BIN, LIB_PATH, REPO
from edge_speech import analysis, evaluate
from edge_speech.config import load_registry
from edge_speech.data import sample_clips

FIXTURE = Path(__file__).parent / "data" / "cv27"
CTC_REPO = "cstr/omniASR-CTC-300M-v2-GGUF"
F16 = f"{CTC_REPO}:omniasr-ctc-300m-v2.gguf"          # no quant tag in the name = the F16 baseline
Q4K = f"{CTC_REPO}:omniasr-ctc-300m-v2-q4_k.gguf"


@pytest.fixture(scope="module")
def registry_dir(tmp_path_factory) -> Path:
    """configs/ with the cv27 dataset pointed at the test fixture."""
    registry = tmp_path_factory.mktemp("configs")
    for name in ("languages.yaml", "backends.yaml"):
        shutil.copy(REPO / "configs" / name, registry / name)
    datasets = yaml.safe_load((REPO / "configs" / "datasets.yaml").read_text())
    datasets["cv27"]["root"] = str(FIXTURE)
    (registry / "datasets.yaml").write_text(yaml.safe_dump(datasets))
    return registry


def test_sample_is_seeded_nested_and_capped(registry_dir: Path) -> None:
    # The paper's clip lists depend on these three properties.
    dataset = load_registry(registry_dir).dataset("cv27")
    full = sample_clips(dataset, "en", None, seed=2027)
    assert sample_clips(dataset, "en", None, seed=2027) == full     # same seed, same order
    assert sample_clips(dataset, "en", 2, seed=2027) == full[:2]    # smaller samples are prefixes
    assert len(sample_clips(dataset, "en", 150, seed=2027)) == 3    # whole split when smaller than the cap


def test_check_languages_writes_selection(registry_dir: Path) -> None:
    command = [sys.executable, str(REPO / "scripts" / "check_languages.py"),
               "--registry-dir", str(registry_dir), "--min-clips", "2"]
    subprocess.run(command, check=True)
    selected = yaml.safe_load((registry_dir / "languages_selected.yaml").read_text())
    assert selected["selected"] == ["en"]


def test_download_status_runs_without_api_key() -> None:
    subprocess.run([sys.executable, str(REPO / "scripts" / "download_cv.py"), "--status"], check=True)


def test_evaluate_resume_and_analyze(registry_dir: Path, tmp_path: Path) -> None:
    results = tmp_path / "results"
    sweep = {
        "defaults": {"dataset": "cv27", "languages": ["en"], "backend": "omniasr", "max_samples": 3,
                     "seed": 2027, "output_dir": str(results)},
        "runs": [
            {"runner": "session", "models": [{"hf": F16}, {"hf": Q4K}]},
            {"runner": "cli", "batch_size": 2, "models": [{"hf": Q4K, "label": "omniasr-ctc-300m-v2-cli-q4_k"}]},
        ],
    }
    sweep_path = tmp_path / "sweep.yaml"
    sweep_path.write_text(yaml.safe_dump(sweep))
    argv = ["--sweep", str(sweep_path), "--registry-dir", str(registry_dir),
            "--crisp-bin", str(CRISP_BIN), "--lib-path", str(LIB_PATH)]

    assert evaluate.main(argv) == 0
    assert evaluate.main(argv) == 0  # resume: nothing left to do

    job_dir = results / "cv27" / "en" / "omniasr"
    for model in ("omniasr-ctc-300m-v2", "omniasr-ctc-300m-v2-q4_k", "omniasr-ctc-300m-v2-cli-q4_k"):
        assert len(evaluate.read_records(job_dir / f"{model}.jsonl")) == 3
        summary = json.loads((job_dir / f"{model}.summary.json").read_text())
        assert summary["peak_rss_bytes"] and summary["model_bpw"]
    assert (results / "cv27" / "en" / "clips.seed2027.n3.tsv").is_file()

    assert analysis.main(["--results-dir", str(results), "--registry-dir", str(registry_dir)]) == 0
    for name in ("summary.csv", "table_model_level_language.csv", "table_model_level_language.md"):
        assert (results / "cv27" / name).is_file()
    rows = {row.model: row for row in analysis.collect_rows(results / "cv27", registry_dir)[0]}
    assert rows["omniasr-ctc-300m-v2-q4_k"].paired_samples == 3  # compared against its F16 baseline
