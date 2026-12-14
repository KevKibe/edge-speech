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


# --- FLEURS (google/fleurs, extracted by scripts/download_fleurs.py) -----------------------

TARGET_SAMPLING_RATE = 16_000
# {split}.tsv has no header; FLEURS' own loading script reads it with these columns.
FLEURS_COLUMNS = ("id", "file_name", "raw_transcription", "transcription", "chars", "num_samples", "gender")
FLEURS_SAMPLING_RATE = 16_000  # num_samples is counted at this rate


@dataclass(frozen=True)
class Clip:
    file_name: str  # wav file name, also the clip id
    sentence_id: str  # FLEURS `id`: the same sentence can have several recordings
    reference: str
    duration_s: float


def read_fleurs_tsv(path: Path) -> list[dict[str, str]]:
    # Transcriptions contain bare quotes, so quoting must be off.
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, fieldnames=FLEURS_COLUMNS, delimiter="\t", quoting=csv.QUOTE_NONE))
    for number, row in enumerate(rows, start=1):
        if None in row or row.get("gender") is None:
            raise ValueError(f"{path}:{number}: expected {len(FLEURS_COLUMNS)} tab-separated columns")
    return rows


def split_clips(spec: DatasetSpec, dataset_lang: str, split: str | None = None) -> list[Clip]:
    split = split or spec.split
    tsv = spec.lang_dir(dataset_lang) / f"{split}.tsv"
    if not tsv.is_file():
        raise FileNotFoundError(f"{tsv} missing: download {dataset_lang} with scripts/download_fleurs.py")
    clips = []
    for row in read_fleurs_tsv(tsv):
        reference = (row.get(spec.text_column) or "").strip()
        if reference and row["file_name"]:
            clips.append(Clip(
                file_name=row["file_name"], sentence_id=row["id"], reference=reference,
                duration_s=int(row["num_samples"]) / FLEURS_SAMPLING_RATE,
            ))
    return clips


def _sentence_order(sentence_id: str) -> tuple[int, str]:
    return (int(sentence_id), "") if sentence_id.isdigit() else (-1, sentence_id)


def sample_clips(
    spec: DatasetSpec, dataset_lang: str, n: int | None, seed: int, split: str | None = None
) -> list[Clip]:
    """Fixed-seed sample of n distinct sentences, one recording each (all sentences if fewer or n is None).

    One RNG per (seed, language, split) first picks one recording of every sentence (sentences in
    id order, recordings in file-name order), then shuffles the sentences once. A sample of n is
    the first n, so smaller samples are prefixes of larger ones.
    """
    split = split or spec.split
    by_sentence: dict[str, list[Clip]] = {}
    for clip in split_clips(spec, dataset_lang, split):
        by_sentence.setdefault(clip.sentence_id, []).append(clip)
    rng = random.Random(f"{seed}/{dataset_lang}/{split}")
    chosen = [
        rng.choice(sorted(by_sentence[sentence_id], key=lambda clip: clip.file_name))
        for sentence_id in sorted(by_sentence, key=_sentence_order)
    ]
    rng.shuffle(chosen)
    return chosen if n is None else chosen[:n]


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    audio, sampling_rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sampling_rate != TARGET_SAMPLING_RATE:
        audio = soxr.resample(audio, sampling_rate, TARGET_SAMPLING_RATE)
    return np.ascontiguousarray(audio, dtype=np.float32), TARGET_SAMPLING_RATE


def check_audio(spec: DatasetSpec, dataset_lang: str, n: int | None, seed: int) -> None:
    """Raise FileNotFoundError, before any model loads, if a sampled clip's audio is missing."""
    lang_dir = spec.lang_dir(dataset_lang)
    missing = [clip.file_name for clip in sample_clips(spec, dataset_lang, n, seed)
               if not (lang_dir / clip.file_name).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} sampled clip(s) missing from {lang_dir} (e.g. {missing[0]}): "
                                f"run scripts/download_fleurs.py --languages {dataset_lang}")


def _iter_fleurs(
    spec: DatasetSpec,
    dataset_lang: str,
    *,
    max_samples: int | None,
    skip_idx: frozenset[int],
    seed: int,
) -> Iterator[Sample]:
    lang_dir = spec.lang_dir(dataset_lang)
    for idx, clip in enumerate(sample_clips(spec, dataset_lang, max_samples, seed)):
        if idx in skip_idx:
            continue
        path = lang_dir / clip.file_name
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing: run scripts/download_fleurs.py --languages {dataset_lang}")
        audio, sampling_rate = load_audio(path)
        yield Sample(idx=idx, sample_id=clip.file_name, audio=audio, sampling_rate=sampling_rate, reference=clip.reference)


ADAPTERS["fleurs"] = _iter_fleurs
