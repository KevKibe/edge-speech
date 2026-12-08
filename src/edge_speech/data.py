from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import soundfile as sf
import soxr

from .config import ConfigError, DatasetSpec


@dataclass
class Sample:
    idx: int
    sample_id: str | None
    audio: np.ndarray
    sampling_rate: int
    reference: str

    @property
    def duration(self) -> float:
        if not self.sampling_rate:
            return 0.0
        return len(self.audio) / self.sampling_rate


# adapter name (datasets.yaml `adapter:`) -> function(spec, dataset_lang, max_samples, skip_idx, seed) -> samples
Adapter = Callable[..., Iterator[Sample]]
ADAPTERS: dict[str, Adapter] = {}


def iter_samples(
    spec: DatasetSpec,
    dataset_lang: str,
    *,
    max_samples: int | None = None,
    skip_idx: frozenset[int] = frozenset(),
    seed: int,
) -> Iterator[Sample]:
    if spec.adapter not in ADAPTERS:
        raise ConfigError(f"dataset {spec.name}: unknown adapter {spec.adapter!r}; known: {sorted(ADAPTERS)}")
    return ADAPTERS[spec.adapter](spec, dataset_lang, max_samples=max_samples, skip_idx=skip_idx, seed=seed)


# --- Common Voice (local extract from the Mozilla Data Collective) -------------------------

TARGET_SAMPLING_RATE = 16_000


@dataclass(frozen=True)
class Clip:
    path: str  # file name under clips/, also the clip id
    sentence: str


def read_tsv(path: Path) -> list[dict[str, str]]:
    # Common Voice sentences contain bare quotes, so quoting must be off.
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def split_clips(spec: DatasetSpec, dataset_lang: str, split: str | None = None) -> list[Clip]:
    split = split or spec.split
    tsv = spec.lang_dir(dataset_lang) / f"{split}.tsv"
    if not tsv.is_file():
        raise FileNotFoundError(f"{tsv} missing: download {dataset_lang} with scripts/download_cv.py")
    clips = []
    for row in read_tsv(tsv):
        sentence = (row.get(spec.text_column) or "").strip()
        if sentence and row.get("path"):
            clips.append(Clip(path=row["path"], sentence=sentence))
    return sorted(clips, key=lambda clip: clip.path)


def sample_clips(
    spec: DatasetSpec, dataset_lang: str, n: int | None, seed: int, split: str | None = None
) -> list[Clip]:
    """Fixed-seed random sample of n clips (the whole split if smaller or n is None).

    The order is one fixed permutation per (seed, locale, split), and a sample of n is its
    first n clips, so smaller samples are subsets of larger ones.
    """
    split = split or spec.split
    clips = split_clips(spec, dataset_lang, split)
    random.Random(f"{seed}/{dataset_lang}/{split}").shuffle(clips)
    return clips if n is None else clips[:n]


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    audio, sampling_rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sampling_rate != TARGET_SAMPLING_RATE:
        audio = soxr.resample(audio, sampling_rate, TARGET_SAMPLING_RATE)
    return np.ascontiguousarray(audio, dtype=np.float32), TARGET_SAMPLING_RATE


def _iter_cv27(
    spec: DatasetSpec,
    dataset_lang: str,
    *,
    max_samples: int | None,
    skip_idx: frozenset[int],
    seed: int,
) -> Iterator[Sample]:
    clips_dir = spec.lang_dir(dataset_lang) / "clips"
    for idx, clip in enumerate(sample_clips(spec, dataset_lang, max_samples, seed)):
        if idx in skip_idx:
            continue
        audio, sampling_rate = load_audio(clips_dir / clip.path)
        yield Sample(idx=idx, sample_id=clip.path, audio=audio, sampling_rate=sampling_rate, reference=clip.sentence)


ADAPTERS["cv27"] = _iter_cv27
