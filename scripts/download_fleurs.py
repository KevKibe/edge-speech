"""Download the FLEURS test split and keep only the sampled clips.

    uv run scripts/download_fleurs.py                       # the 12 languages in configs/languages.yaml
    uv run scripts/download_fleurs.py --languages sw_ke ha_ng
    uv run scripts/download_fleurs.py --status              # what is there; downloads nothing

FLEURS is google/fleurs on Hugging Face (CC-BY 4.0), pinned to REVISION. Its loading script is
not used: for each language this fetches data/{config}/test.tsv with hf_hub_download, draws the
seeded sample the evaluator uses (edge_speech.data.sample_clips: --n distinct sentences, one
recording each), and, if any sampled wav is missing, downloads data/{config}/audio/test.tar.gz and
extracts only those wavs to data/fleurs/{config}/.

Resumable: a language whose sampled wavs are all present is skipped, an interrupted archive
download resumes, and the archive is deleted once its clips are out (--keep-archives keeps it).
No API key is needed; HF_TOKEN is used if set.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
from pathlib import Path, PurePosixPath

from huggingface_hub import hf_hub_download

from edge_speech.config import DEFAULT_REGISTRY_DIR, DEFAULT_SEED, DatasetSpec, load_registry
from edge_speech.data import Clip, sample_clips

REPO = "google/fleurs"
REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"  # google/fleurs main on 2026-12-14
DEFAULT_N = 100
DOWNLOAD_DIR = ".download"  # under the dataset root; archives and test.tsv as fetched


def _fetch(path_in_repo: str, download_dir: Path) -> Path:
    return Path(hf_hub_download(REPO, path_in_repo, repo_type="dataset", revision=REVISION, local_dir=download_dir))


def fetch_tsv(dataset: DatasetSpec, config: str) -> Path:
    tsv = dataset.lang_dir(config) / f"{dataset.split}.tsv"
    if not tsv.is_file():
        fetched = _fetch(f"data/{config}/{dataset.split}.tsv", dataset.root / DOWNLOAD_DIR)
        tsv.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(fetched, tsv)
    return tsv


def missing_clips(dataset: DatasetSpec, config: str, clips: list[Clip]) -> set[str]:
    return {clip.file_name for clip in clips if not (dataset.lang_dir(config) / clip.file_name).is_file()}


def extract_clips(archive: Path, wanted: set[str], dest: Path) -> set[str]:
    """Stream the archive and write the members whose base name is in `wanted` to dest/.

    Returns the names not found. Only base names are used, so member paths can't escape dest.
    """
    dest.mkdir(parents=True, exist_ok=True)
    left = set(wanted)
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            name = PurePosixPath(member.name).name
            if not member.isfile() or name not in left:
                continue
            source = tar.extractfile(member)
            if source is None:
                continue
            part = dest / f"{name}.part"
            with source, open(part, "wb") as out:
                shutil.copyfileobj(source, out)
            part.replace(dest / name)
            left.discard(name)
            if not left:
                break
    return left


def download_language(dataset: DatasetSpec, config: str, n: int, seed: int, keep_archive: bool) -> None:
    fetch_tsv(dataset, config)
    clips = sample_clips(dataset, config, n, seed)
    wanted = missing_clips(dataset, config, clips)
    if not wanted:
        return
    download_dir = dataset.root / DOWNLOAD_DIR
    print(f"{config}: {len(wanted)} of {len(clips)} sampled clips missing; downloading the {dataset.split} audio")
    archive = _fetch(f"data/{config}/audio/{dataset.split}.tar.gz", download_dir)
    not_found = extract_clips(archive, wanted, dataset.lang_dir(config))
    if not_found:
        raise RuntimeError(f"{len(not_found)} sampled clip(s) not in {archive.name} (e.g. {sorted(not_found)[0]})")
    if not keep_archive:
        archive.unlink()


def _summary_line(dataset: DatasetSpec, config: str, name: str, n: int, seed: int, status: str | None) -> str:
    if not (dataset.lang_dir(config) / f"{dataset.split}.tsv").is_file():
        return f"{config:<7} {name:<16} {'-':>6} {'-':>7}  {status or 'not downloaded'}"
    clips = sample_clips(dataset, config, n, seed)
    missing = missing_clips(dataset, config, clips)
    present = [clip for clip in clips if clip.file_name not in missing]
    hours = sum(clip.duration_s for clip in present) / 3600
    if status is None:
        status = "complete" if not missing else f"{len(missing)} clip(s) missing"
    return f"{config:<7} {name:<16} {len(present):>6} {hours:>7.3f}  {status}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--languages", nargs="+", help="FLEURS configs (default: all in configs/languages.yaml)")
    p.add_argument("--n", type=int, default=DEFAULT_N, help="sentences per language (default: %(default)s)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="sample seed (default: %(default)s)")
    p.add_argument("--dataset", help="dataset key in configs/datasets.yaml (default: its only entry)")
    p.add_argument("--registry-dir", type=Path, default=DEFAULT_REGISTRY_DIR)
    p.add_argument("--status", action="store_true", help="report what is downloaded and exit")
    p.add_argument("--keep-archives", action="store_true", help="keep each test.tar.gz after extracting")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    registry = load_registry(args.registry_dir)
    dataset = registry.dataset(args.dataset or registry.default_dataset)
    if dataset.adapter != "fleurs":
        sys.exit(f"dataset {dataset.name} uses adapter {dataset.adapter!r}, not fleurs")
    configs = args.languages or list(dataset.languages)
    unknown = [config for config in configs if config not in dataset.languages]
    if unknown:
        sys.exit(f"not {dataset.name} languages in configs/: {unknown}")

    failures: dict[str, str] = {}
    if not args.status:
        for config in configs:
            try:
                download_language(dataset, config, args.n, args.seed, args.keep_archives)
            except (OSError, RuntimeError, ValueError, tarfile.TarError) as exc:
                print(f"{config}: failed: {exc}")
                failures[config] = "failed (re-run to retry)"

    print(f"\n{dataset.name} {dataset.split}, {args.n} sentences per language, seed {args.seed}, in {dataset.root}")
    print(f"{'config':<7} {'language':<16} {'clips':>6} {'hours':>7}  status")
    for config in configs:
        print(_summary_line(dataset, config, registry.languages[config].name, args.n, args.seed, failures.get(config)))
    if failures:
        print(f"\nFailed (re-run to retry): {' '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
