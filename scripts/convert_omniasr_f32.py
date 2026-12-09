"""Run a CrispASR omniASR converter, but keep every tensor at F32 (the released checkpoints' precision).

CrispASR v0.8.55's convert-omniasr-{ctc,llm}-to-gguf.py always store weight matrices as F16 (norms,
biases and 1-D tensors as F32). This loads the converter's source, switches its weight branch to
F32, checks that the switch applied, and runs it with the remaining arguments:

    python scripts/convert_omniasr_f32.py CrispASR/models/convert-omniasr-ctc-to-gguf.py \
        --input models/src/omniASR-CTC-1B --output models/omniasr-ctc-1b-f32.gguf

The CrispASR checkout is not modified. If a later CrispASR changes these lines, this fails loudly
instead of silently writing F16.
"""

from __future__ import annotations

import sys
from pathlib import Path

# The weight branch of each converter, and its F32 replacement. Each pattern must occur exactly
# as many times as listed, so a converter change is caught rather than half-patched.
REPLACEMENTS = {
    "convert-omniasr-ctc-to-gguf.py": [("data = f16(t)", "data = f32(t)", 1)],
    "convert-omniasr-llm-to-gguf.py": [
        ("data = f16(t)", "data = f32(t)", 1),
        ("dtype = GGMLQuantizationType.F16", "dtype = GGMLQuantizationType.F32", 1),
    ],
}


def patched_source(converter: Path) -> str:
    try:
        replacements = REPLACEMENTS[converter.name]
    except KeyError:
        raise SystemExit(f"unknown converter {converter.name}: expected one of {', '.join(REPLACEMENTS)}")
    source = converter.read_text(encoding="utf-8")
    for old, new, count in replacements:
        found = source.count(old)
        if found != count:
            raise SystemExit(f"{converter}: expected {count} occurrence(s) of {old!r}, found {found}")
        source = source.replace(old, new)
    if "f16(t)" in source.replace("def f16(t)", ""):
        raise SystemExit(f"{converter}: a weight still goes through f16() after patching")
    return source


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    converter = Path(sys.argv[1])
    source = patched_source(converter)
    sys.argv = [str(converter), *sys.argv[2:]]
    exec(compile(source, str(converter), "exec"), {"__name__": "__main__", "__file__": str(converter)})


if __name__ == "__main__":
    main()
