"""Read a GGUF file's header: parameter count, tensor types and bits per weight.

    python -m edge_speech.gguf_info models/omniasr-ctc-7b-q4_k.gguf [...]

bits_per_weight = file size × 8 / parameter count, so metadata and any tensors kept at
higher precision (norms, biases, embeddings) count against it. Files that aren't GGUF
(e.g. whisper.cpp's legacy ggml .bin) report only their size.
"""

from __future__ import annotations

import struct
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

GGUF_MAGIC = b"GGUF"
# ggml_type ids (ggml.h)
GGML_TYPES = {
    0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 6: "q5_0", 7: "q5_1", 8: "q8_0", 9: "q8_1",
    10: "q2_k", 11: "q3_k", 12: "q4_k", 13: "q5_k", 14: "q6_k", 15: "q8_k", 16: "iq2_xxs",
    17: "iq2_xs", 18: "iq3_xxs", 19: "iq1_s", 20: "iq4_nl", 21: "iq3_s", 22: "iq2_s", 23: "iq4_xs",
    24: "i8", 25: "i16", 26: "i32", 27: "i64", 28: "f64", 29: "iq1_m", 30: "bf16",
    34: "tq1_0", 35: "tq2_0",
}
# gguf metadata value types -> struct format (strings = 8, arrays = 9 are handled separately)
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY = 8, 9


@dataclass
class ModelInfo:
    path: str
    file_bytes: int
    params: int | None = None
    tensor_types: dict[str, int] = field(default_factory=dict)  # type -> parameter count

    @property
    def bits_per_weight(self) -> float | None:
        if not self.params:
            return None
        return self.file_bytes * 8 / self.params

    def as_dict(self) -> dict[str, object]:
        bpw = self.bits_per_weight
        return {
            "model_file_bytes": self.file_bytes,
            "model_params": self.params,
            "model_bpw": None if bpw is None else round(bpw, 4),
        }


def _read(f: BinaryIO, fmt: str) -> int | float:
    size = struct.calcsize("<" + fmt)
    return struct.unpack("<" + fmt, f.read(size))[0]


def _read_string(f: BinaryIO) -> str:
    length = int(_read(f, "Q"))
    return f.read(length).decode("utf-8", errors="replace")


def _skip_value(f: BinaryIO, value_type: int) -> None:
    if value_type == STRING:
        _read_string(f)
    elif value_type == ARRAY:
        item_type = int(_read(f, "I"))
        count = int(_read(f, "Q"))
        if item_type in SCALARS:
            f.seek(struct.calcsize("<" + SCALARS[item_type]) * count, 1)
        else:
            for _ in range(count):
                _skip_value(f, item_type)
    elif value_type in SCALARS:
        f.seek(struct.calcsize("<" + SCALARS[value_type]), 1)
    else:
        raise ValueError(f"unknown GGUF value type {value_type}")


def model_info(path: str | Path) -> ModelInfo:
    path = Path(path)
    info = ModelInfo(path=str(path), file_bytes=path.stat().st_size)
    with open(path, "rb") as f:
        if f.read(4) != GGUF_MAGIC:
            return info
        _read(f, "I")  # version
        n_tensors = int(_read(f, "Q"))
        n_kv = int(_read(f, "Q"))
        for _ in range(n_kv):
            _read_string(f)
            _skip_value(f, int(_read(f, "I")))
        counts: Counter[str] = Counter()
        for _ in range(n_tensors):
            _read_string(f)
            n_dims = int(_read(f, "I"))
            n_elements = 1
            for _ in range(n_dims):
                n_elements *= int(_read(f, "Q"))
            tensor_type = int(_read(f, "I"))
            _read(f, "Q")  # offset
            counts[GGML_TYPES.get(tensor_type, f"type{tensor_type}")] += n_elements
    info.params = sum(counts.values())
    info.tensor_types = dict(counts.most_common())
    return info


def main(argv: list[str] | None = None) -> int:
    paths = sys.argv[1:] if argv is None else argv
    if not paths:
        print(__doc__, file=sys.stderr)
        return 2
    print("file\tbytes\tparams\tbits_per_weight\ttensor_types")
    for path in paths:
        info = model_info(path)
        bpw = info.bits_per_weight
        types = ",".join(f"{name}:{count / info.params:.1%}" for name, count in info.tensor_types.items()) if info.params else ""
        print(f"{path}\t{info.file_bytes}\t{info.params or ''}\t{'' if bpw is None else f'{bpw:.3f}'}\t{types}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
