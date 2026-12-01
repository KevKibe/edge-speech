from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np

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


# adapter name (datasets.yaml `adapter:`) -> function(spec, dataset_lang, max_samples, skip_idx) -> samples
Adapter = Callable[..., Iterator[Sample]]
ADAPTERS: dict[str, Adapter] = {}


def iter_samples(
    spec: DatasetSpec,
    dataset_lang: str,
    *,
    max_samples: int | None = None,
    skip_idx: frozenset[int] = frozenset(),
) -> Iterator[Sample]:
    if spec.adapter not in ADAPTERS:
        raise ConfigError(f"dataset {spec.name}: unknown adapter {spec.adapter!r}; known: {sorted(ADAPTERS)}")
    return ADAPTERS[spec.adapter](spec, dataset_lang, max_samples=max_samples, skip_idx=skip_idx)
