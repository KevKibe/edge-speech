"""Run a CrispASR omniASR converter with low memory use, writing weights at F16 or F32.

    python scripts/convert_omniasr.py --weights f32 CrispASR/models/convert-omniasr-ctc-to-gguf.py \
        --input models/src/omniASR-CTC-1B --output models/omniasr-ctc-1b-f32.gguf

--weights f16 gives the converter's own output; --weights f32 keeps every tensor at F32, the
released checkpoints' precision (CrispASR v0.8.55's converters always store weight matrices as
F16). Either way the converter's code runs unchanged apart from three things done here:

* the checkpoint is memory-mapped (torch.load(mmap=True)) instead of read into RAM, so its
  pages come from disk on demand and the kernel can drop them again;
* each tensor is converted to its output type only when the GGUF writer writes it (the writer
  then releases it), instead of every converted copy being held until the end;
* for f32, the converter's weight branch is switched from F16 to F32.

Without this, converting holds the whole checkpoint plus a converted copy of it: about 35 GB for
omniASR-LLM-3B at F32. With it, resident memory stays at a few GB, mostly the largest tensors.
The CrispASR checkout is not modified. If a later CrispASR changes the patched lines, this stops
with an error instead of converting differently.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Exact converter lines this script replaces, with how often each must occur.
CAST_REPLACEMENTS = [
    ("return t.astype(np.float16) if t.dtype == np.float32 else t",
     "return _lazy_cast(t, np.float16) if t.dtype == np.float32 else t", 1),
    ("return t.astype(np.float32)", "return _lazy_cast(t, np.float32)", 1),
]
F32_REPLACEMENTS = {
    "convert-omniasr-ctc-to-gguf.py": [("data = f16(t)", "data = f32(t)", 1)],
    "convert-omniasr-llm-to-gguf.py": [
        ("data = f16(t)", "data = f32(t)", 1),
        ("dtype = GGMLQuantizationType.F16", "dtype = GGMLQuantizationType.F32", 1),
    ],
}


class LazyCast:
    """A tensor converted to `dtype` only when written: what GGUFWriter needs of an ndarray."""

    def __init__(self, array: np.ndarray, dtype: Any) -> None:
        self._array = array
        self.dtype = np.dtype(dtype)
        self.shape = array.shape
        self.nbytes = array.size * self.dtype.itemsize

    def tofile(self, fp: Any) -> None:
        converted = np.ascontiguousarray(self._array, dtype=self.dtype)
        converted.tofile(fp)
        self._array = None  # the writer drops its reference next; drop ours too

    def byteswap(self, inplace: bool = False) -> np.ndarray:  # only on big-endian hosts
        return np.ascontiguousarray(self._array, dtype=self.dtype).byteswap(inplace=inplace)


def _lazy_cast(array: np.ndarray, dtype: Any) -> LazyCast:
    return LazyCast(array, dtype)


def _replace(source: str, path: Path, replacements: list[tuple[str, str, int]]) -> str:
    for old, new, count in replacements:
        found = source.count(old)
        if found != count:
            raise SystemExit(f"{path}: expected {count} occurrence(s) of {old!r}, found {found}")
        source = source.replace(old, new)
    return source


def patched_source(converter: Path, weights: str) -> str:
    if converter.name not in F32_REPLACEMENTS:
        raise SystemExit(f"unknown converter {converter.name}: expected one of {', '.join(F32_REPLACEMENTS)}")
    source = _replace(converter.read_text(encoding="utf-8"), converter, CAST_REPLACEMENTS)
    if weights == "f32":
        source = _replace(source, converter, F32_REPLACEMENTS[converter.name])
        if "f16(t)" in source.replace("def f16(t)", ""):
            raise SystemExit(f"{converter}: a weight still goes through f16() after patching")
    return source


def mmap_torch_load() -> None:
    """Make torch.load memory-map checkpoints (zip format); fall back to a normal load otherwise."""
    import torch

    original = torch.load

    def load(*args: Any, **kwargs: Any) -> Any:
        if "mmap" not in kwargs:
            try:
                return original(*args, mmap=True, **kwargs)
            except RuntimeError as exc:  # e.g. a legacy (non-zip) checkpoint
                print(f"  [convert_omniasr] mmap load failed ({exc}); loading into RAM", file=sys.stderr)
        return original(*args, **kwargs)

    torch.load = load


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--weights", choices=["f16", "f32"], required=True, help="type of the weight matrices")
    parser.add_argument("converter", type=Path, help="CrispASR/models/convert-omniasr-{ctc,llm}-to-gguf.py")
    args, rest = parser.parse_known_args()

    source = patched_source(args.converter, args.weights)
    mmap_torch_load()
    sys.argv = [str(args.converter), *rest]
    namespace = {"__name__": "__main__", "__file__": str(args.converter), "_lazy_cast": _lazy_cast}
    exec(compile(source, str(args.converter), "exec"), namespace)


if __name__ == "__main__":
    main()
