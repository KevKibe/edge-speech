"""End to end on a tiny FLEURS-format fixture (tests/data/fleurs): sampling, evaluation with both
runners and two quant levels, resume, and analysis. Uses the real crispasr build and real
omniASR-CTC-300M GGUFs.

The fixture's speech is cut from tests/data/jfk.wav (no FLEURS audio). It sits under sw_ke only
because the language key must be in configs/languages.yaml; the language plays no part here.
Sentence 1 has two recordings, so a sample holds two clips."""

import importlib.util
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import yaml

from conftest import CRISP_BIN, LIB_PATH, REPO
from edge_speech import analysis, evaluate
from edge_speech.config import load_registry
from edge_speech.data import sample_clips

FIXTURE = Path(__file__).parent / "data" / "fleurs"
LANG = "sw_ke"
CTC_REPO = "cstr/omniASR-CTC-300M-v2-GGUF"
F16 = f"{CTC_REPO}:omniasr-ctc-300m-v2.gguf"          # no quant tag in the name = the F16 baseline
Q4K = f"{CTC_REPO}:omniasr-ctc-300m-v2-q4_k.gguf"


@pytest.fixture(scope="module")
def registry_dir(tmp_path_factory) -> Path:
    """configs/ with the fleurs dataset pointed at the test fixture."""
    registry = tmp_path_factory.mktemp("configs")
    for name in ("languages.yaml", "backends.yaml"):
        shutil.copy(REPO / "configs" / name, registry / name)
    datasets = yaml.safe_load((REPO / "configs" / "datasets.yaml").read_text())
    datasets["fleurs"]["root"] = str(FIXTURE)
    (registry / "datasets.yaml").write_text(yaml.safe_dump(datasets))
    return registry


def test_sample_is_seeded_nested_and_one_per_sentence(registry_dir: Path) -> None:
    # The paper's clip lists depend on these properties.
    dataset = load_registry(registry_dir).dataset("fleurs")
    full = sample_clips(dataset, LANG, None, seed=2027)
    assert sample_clips(dataset, LANG, None, seed=2027) == full     # same seed, same sample
    assert sample_clips(dataset, LANG, 1, seed=2027) == full[:1]    # smaller samples are prefixes
    assert sorted(clip.sentence_id for clip in full) == ["1", "2"]  # one recording per sentence
    assert len(sample_clips(dataset, LANG, 100, seed=2027)) == 2    # every sentence when fewer than the cap


def test_download_status_runs_offline(registry_dir: Path) -> None:
    script = REPO / "scripts" / "download_fleurs.py"
    subprocess.run([sys.executable, str(script), "--status", "--registry-dir", str(registry_dir),
                    "--languages", LANG], check=True)


def test_download_extracts_only_sampled_clips(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("download_fleurs", REPO / "scripts" / "download_fleurs.py")
    download_fleurs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(download_fleurs)
    archive = tmp_path / "test.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:  # members are matched by base name, whatever the folder
        for name in ("1001.wav", "1003.wav"):
            tar.add(FIXTURE / LANG / name, arcname=f"test/{name}")
    left = download_fleurs.extract_clips(archive, {"1003.wav"}, tmp_path / "out")
    assert not left and [path.name for path in (tmp_path / "out").iterdir()] == ["1003.wav"]


def test_evaluate_resume_and_analyze(registry_dir: Path, tmp_path: Path) -> None:
    results = tmp_path / "results"
    sweep = {
        "defaults": {"dataset": "fleurs", "languages": [LANG], "backend": "omniasr", "max_samples": 100,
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

    job_dir = results / "fleurs" / LANG / "omniasr"
    for model in ("omniasr-ctc-300m-v2", "omniasr-ctc-300m-v2-q4_k", "omniasr-ctc-300m-v2-cli-q4_k"):
        assert len(evaluate.read_records(job_dir / f"{model}.jsonl")) == 2
        summary = json.loads((job_dir / f"{model}.summary.json").read_text())
        assert summary["peak_rss_bytes"] and summary["model_bpw"]
    assert (results / "fleurs" / LANG / "clips.seed2027.n100.tsv").is_file()

    assert analysis.main(["--results-dir", str(results), "--registry-dir", str(registry_dir)]) == 0
    for name in ("summary.csv", "table_model_level_language.csv", "table_model_level_language.md"):
        assert (results / "fleurs" / name).is_file()
    rows = {row.model: row for row in analysis.collect_rows(results / "fleurs", registry_dir)[0]}
    assert rows["omniasr-ctc-300m-v2-q4_k"].paired_samples == 2  # compared against its F16 baseline
