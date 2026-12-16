"""omniASR on GPU with Meta's PyTorch pipeline: WER, CER and RTFx as a reference for the CPU/GGUF runs.

Same 100 FLEURS clips per language, same normalization and same corpus WER/CER/RTFx as
edge-speech-eval, so the numbers line up with results/fleurs/. Runs CTC 300M -> 7B, then LLM 300M -> 7B,
on every language. Defaults to the v1 checkpoints, the ones the GGUF models were converted from.

  uv run --with omnilingual-asr --with torchaudio==2.8.0 --with "pyarrow<26" scripts/eval_gpu.py --delete-after        # everything, bf16, one model on disk at a time
  uv run --with omnilingual-asr --with torchaudio==2.8.0 --with "pyarrow<26" scripts/eval_gpu.py --dtype float32       # same precision as the F32 GGUF
  uv run --with omnilingual-asr --with torchaudio==2.8.0 --with "pyarrow<26" scripts/eval_gpu.py --sizes 300M --languages sw_ke yo_ng

Writes results/gpu/fleurs/{lang}/{card}-{dtype}.{jsonl,summary.json} and results/gpu/summary.csv.
Finished jobs are skipped on re-run.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

from edge_speech.config import load_registry
from edge_speech.data import load_audio, sample_clips
from edge_speech.metrics import corpus_scores

SIZES = ["300M", "1B", "3B", "7B"]
MAX_PIECE_S = 35.0  # clips longer than this are split (pipeline limit: under 40 s)


def fairseq2_cache() -> Path:
    """Where fairseq2 downloads checkpoints (same lookup order as fairseq2.assets.dirs)."""
    if os.environ.get("FAIRSEQ2_CACHE_DIR"):
        return Path(os.environ["FAIRSEQ2_CACHE_DIR"]).expanduser()
    if os.environ.get("XDG_CACHE_HOME"):
        return Path(os.environ["XDG_CACHE_HOME"]).expanduser() / "fairseq2/assets"
    return Path("~/.cache/fairseq2/assets").expanduser()


def cache_entries() -> set[Path]:
    cache = fairseq2_cache()
    return set(cache.iterdir()) if cache.is_dir() else set()


def split_long(audio, sr):
    """Split a clip over MAX_PIECE_S into near-equal pieces (the pipeline rejects audio of 40 s or more).

    Each cut goes at the quietest 20 ms within 2 s of an even split point, so words are rarely cut.
    Pieces are at most MAX_PIECE_S + 2 s long.
    """
    n = math.ceil(len(audio) / (MAX_PIECE_S * sr))
    frame, window = int(0.02 * sr), int(2 * sr)
    cuts = []
    for k in range(1, n):
        lo = k * len(audio) // n - window
        energy = np.convolve(audio[lo : lo + 2 * window] ** 2, np.ones(frame), "valid")
        cuts.append(lo + int(energy.argmin()) + frame // 2)
    return np.split(audio, cuts)


def transcribe_timed(pipe, batch, lang):
    """Run one batch; return one prediction per clip (pieces joined), pieces per clip, and wall time."""
    pieces = [split_long(a, sr) for a, sr, _ in batch]
    inputs = [{"waveform": p, "sample_rate": sr} for ps, (_, sr, _) in zip(pieces, batch) for p in ps]
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = pipe.transcribe(inputs, lang=None if lang is None else [lang] * len(inputs), batch_size=len(batch))
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    preds, pos = [], 0
    for ps in pieces:
        preds.append(" ".join(out[pos : pos + len(ps)]))
        pos += len(ps)
    return preds, [len(ps) for ps in pieces], wall


def run_job(pipe, spec, lang_key, omni_code, is_llm, args, out_dir):
    clips = sample_clips(spec, lang_key, args.max_samples, args.seed)
    audio = [(*load_audio(spec.lang_dir(lang_key) / c.file_name), c) for c in clips]
    lang = omni_code if is_llm else None
    transcribe_timed(pipe, audio[:1], lang)  # warm-up, not timed

    records = []
    for i in range(0, len(audio), args.batch_size):
        batch = audio[i : i + args.batch_size]
        preds, n_pieces, wall = transcribe_timed(pipe, batch, lang)
        total = sum(len(a) / sr for a, sr, _ in batch)
        for j, ((a, sr, clip), pred, n) in enumerate(zip(batch, preds, n_pieces)):
            dur = len(a) / sr
            records.append({
                "idx": i + j, "sample_id": clip.file_name, "reference": clip.reference,
                "prediction": pred, "duration": dur, "latency": wall * dur / total,  # batch time split by duration
                "pieces": n,  # > 1: clip was split for the pipeline's 40 s limit
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{args.label}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    return corpus_scores(records).as_dict()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kinds", nargs="+", default=["CTC", "LLM"], choices=["CTC", "LLM"])
    p.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    p.add_argument("--languages", nargs="+", help="FLEURS configs (default: all in configs/languages.yaml)")
    p.add_argument("--v2", action="store_true", help="use the *_v2 checkpoints instead of v1")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--batch-size", type=int, default=1, help="1 matches the CPU runs' per-clip timing")
    p.add_argument("--max-samples", type=int, default=100)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--out", type=Path, default=Path("results/gpu"))
    p.add_argument("--delete-after", action="store_true",
                   help="delete each model's downloaded checkpoint once its languages are done "
                        "(only files this run downloaded; anything cached before is kept)")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device found")
    gpu = torch.cuda.get_device_name()
    registry = load_registry()
    spec = registry.dataset("fleurs")
    languages = args.languages or list(registry.languages)
    rows = []

    for kind in args.kinds:
        for size in args.sizes:
            card = f"omniASR_{kind}_{size}" + ("_v2" if args.v2 else "")
            args.label = f"{card}-{args.dtype}"
            todo = [l for l in languages
                    if not (args.out / "fleurs" / l / f"{args.label}.summary.json").is_file()]
            if todo:
                cached_before = cache_entries()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                pipe = ASRInferencePipeline(model_card=card, device="cuda", dtype=getattr(torch, args.dtype))
                load_s = time.perf_counter() - t0
            for lang_key in languages:
                out_dir = args.out / "fleurs" / lang_key
                summary_path = out_dir / f"{args.label}.summary.json"
                if lang_key in todo:
                    try:
                        scores = run_job(pipe, spec, lang_key, registry.languages[lang_key].omni_code,
                                         kind == "LLM", args, out_dir)
                    except Exception as exc:  # one bad job shouldn't stop the sweep
                        print(f"FAIL {args.label} {lang_key}: {exc!r}")
                        continue
                    scores |= {"model": card, "kind": kind, "size": size, "dtype": args.dtype,
                               "language": lang_key, "batch_size": args.batch_size, "gpu": gpu,
                               "load_s": load_s, "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30}
                    summary_path.write_text(json.dumps(scores, indent=2))
                scores = json.loads(summary_path.read_text())
                rows.append(scores)
                print(f"{args.label:<32} {lang_key:<7} WER {scores['wer']:.3f}  CER {scores['cer']:.3f}  "
                      f"RTFx {scores['rtfx']:.1f}")
            if todo:
                del pipe
                gc.collect()
                torch.cuda.empty_cache()
                if args.delete_after:
                    for entry in cache_entries() - cached_before:
                        print(f"delete {entry}")
                        shutil.rmtree(entry) if entry.is_dir() else entry.unlink()

    if rows:
        cols = ["model", "kind", "size", "dtype", "language", "samples", "wer", "cer", "rtf", "rtfx",
                "total_audio_s", "total_latency_s", "load_s", "peak_vram_gb", "batch_size", "gpu"]
        with open(args.out / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
