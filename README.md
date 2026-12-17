# Quantized ASR for African languages on CPU

This repo measures what GGUF quantization does to the accuracy and speed of Meta's Omnilingual ASR
(omniASR) on CPU, for 12 African languages in five script groups. It is the code for a Deep Learning
Indaba 2027 paper.

- **Models:** omniASR-CTC and omniASR-LLM at 300M, 1B, 3B and 7B.
- **Levels:** each model is converted to GGUF and quantized from F32 down to Q2_K.
- **Data:** the FLEURS test split, 100 sentences per language.
- **Runtime:** all inference runs CPU-only through
  [CrispASR](https://github.com/CrispStrobe/CrispASR) v0.8.55.

Each run reports WER/CER with confidence intervals, real-time factor, latency, peak memory and
model size. [docs/methodology.md](docs/methodology.md) explains how everything is measured.

## Quickstart

Needs Python 3.12, [uv](https://docs.astral.sh/uv/), git, CMake and a C++ compiler. This smoke run
needs about 10 GB of disk.

```bash
# 1. Linux only: OpenBLAS (without it the CrispASR build fails to link `cblas_sgemm`)
apt-get install -y software-properties-common && add-apt-repository -y universe
apt-get update && apt-get install -y libopenblas-dev

# 2. Environment and the pinned CrispASR build (bin/crispasr, bin/crispasr-quantize, libcrispasr)
uv sync --group dev
./build_binary.sh
uv pip install -e CrispASR/python        # re-run after any `uv sync`
export CRISPASR_LIB_PATH=$PWD/CrispASR/build/src/libcrispasr.$([ "$(uname)" = Darwin ] && echo dylib || echo so)

# 3. FLEURS data for one language (100 sampled clips -> data/fleurs/luo_ke/, no API key needed)
uv run scripts/download_fleurs.py --languages luo_ke

# 4. The 300M models as GGUF (-> models/)
scripts/make_models.sh --size 300M --delete-source

# 5. Smoke sweep: 5 clips per downloaded language, Q2_K, CTC and LLM
uv run edge-speech-eval --sweep configs/sweeps/fleurs_smoke_300m.yaml
uv run edge-speech-analyze --results-dir results/smoke-300m
```

Results land in `results/smoke-300m/fleurs/`:

```
luo_ke/{backend}/{model}.jsonl          one record per utterance
luo_ke/{backend}/{model}.summary.json   corpus WER/CER, speed, memory for the job
summary.csv, table_model_level_language.{csv,md}, plots/
```

Runs resume: re-run the same command after an interruption.

## Full paper runs

```bash
uv run scripts/download_fleurs.py                   # all 12 languages (~6 GB downloaded, ~1 GB kept)
scripts/make_models.sh --size all --delete-source   # 8 models; the 7B ones need ~30 GB RAM, ~190 GB disk
for sweep in configs/sweeps/fleurs_omniasr_*.yaml; do uv run edge-speech-eval --sweep "$sweep"; done
uv run edge-speech-analyze                          # -> results/fleurs/
```

Run one model size at a time and delete its models once its sweeps are done.

## GPU reference runs

To compare against GPU, [scripts/eval_gpu.py](scripts/eval_gpu.py) runs the original PyTorch
checkpoints through Meta's [omnilingual-asr](https://github.com/facebookresearch/omnilingual-asr)
pipeline on a CUDA GPU. It uses the same FLEURS clips, normalization and WER/CER/RTFx as the CPU
sweeps. It runs omniASR-CTC 300M → 7B, then omniASR-LLM 300M → 7B, on all 12 languages, and
defaults to the v1 checkpoints that the GGUF models were converted from.

```bash
apt-get install -y software-properties-common && add-apt-repository -y universe
apt-get update && apt-get install -y libopenblas-dev
apt-get install -y libtbb12 libsndfile1   
uv sync
uv run scripts/download_fleurs.py                                   # if the data isn't there yet
uv run --with omnilingual-asr --with torchaudio==2.8.0 --with "pyarrow<26" scripts/eval_gpu.py --delete-after    # all models and languages, bf16
uv run --with omnilingual-asr --with torchaudio==2.8.0 --with "pyarrow<26" scripts/eval_gpu.py --dtype float32   # same precision as the F32 GGUF
uv run --with omnilingual-asr --with torchaudio==2.8.0 --with "pyarrow<26" scripts/eval_gpu.py --kinds CTC --sizes 300M 1B --languages sw_ke yo_ng
```

The two pins keep the environment consistent with omnilingual-asr's fairseq2 (≤ 0.6.0), which needs
torch 2.8.0 and numpy 1.x but doesn't pin the rest. `torchaudio==2.8.0`: newer torchaudio fails to
load on torch 2.8.0 (`undefined symbol: torch_library_impl`). `pyarrow<26`: pyarrow 26 requires
NumPy 2 (`pyarrow requires NumPy 2.0 or newer, found 1.26.4`).

Results land in `results/gpu/`:

```
fleurs/{language}/{card}-{dtype}.jsonl          one record per utterance
fleurs/{language}/{card}-{dtype}.summary.json   corpus WER/CER, RTFx, load time, peak VRAM
summary.csv                                     one row per model × language
```

Checkpoints download to `~/.cache/fairseq2/assets/` (or `$FAIRSEQ2_CACHE_DIR`) on first use.
`--delete-after` deletes each model's download once all its languages are done, so only one model
is on disk at a time (about 50 GB peak instead of about 120 GB). It only deletes what the run itself
downloaded. Other options: `--v2` for the
`*_v2` checkpoints, `--batch-size` (default 1, which matches the CPU runs' per-clip timing). The
7B LLM needs about 17 GiB of VRAM, and the pipeline only accepts clips shorter than 40 s, so the 5 sampled clips longer than 35 s (3 Hausa, 1 Igbo, 1 Somali) are split at quiet points and the transcripts joined (`pieces` in the jsonl). Unlike
the CPU runs, the LLM models are conditioned on the correct language code (see the known issue
under [Languages](#languages)). Runs resume: finished jobs are skipped.

## What's where

| Path | What it does |
|---|---|
| [scripts/download_fleurs.py](scripts/download_fleurs.py) | Downloads FLEURS at a pinned revision and extracts only the sampled clips (`--status` shows progress) |
| [scripts/make_models.sh](scripts/make_models.sh) | Downloads omniASR checkpoints, converts to F32/F16 GGUF, quantizes, logs bits per weight to `models/models.tsv` |
| [scripts/convert_omniasr.py](scripts/convert_omniasr.py) | Low-memory wrapper around CrispASR's converter (used by `make_models.sh`) |
| [build_binary.sh](build_binary.sh) | Builds the pinned CrispASR from source into `bin/` |
| `edge-speech-eval` ([evaluate.py](src/edge_speech/evaluate.py)) | Runs a sweep: transcribes, scores and times every job; resumable |
| `edge-speech-analyze` ([analysis.py](src/edge_speech/analysis.py)) | Bootstrap CIs, paired tests vs F32, tables and plots |
| [scripts/eval_gpu.py](scripts/eval_gpu.py) | GPU reference runs with the PyTorch checkpoints: WER, CER, RTFx per model × language |
| [scripts/measure_peak_ram.py](scripts/measure_peak_ram.py) | Peak RSS, RTFx and median per-clip RTF of every GGUF model in crispasr on CPU: 5 clips incl. the longest, 4 threads pinned to cores 0-3, 1 warm-up + 3 timed passes, one process at a time; logs CPU, crispasr version and commit (Linux: `taskset`, GNU `time`). `--build --delete-after` builds, measures and deletes one variant at a time |
| [configs/sweeps/](configs/sweeps/) | What to run: one sweep per model (`fleurs_omniasr_*`) and one smoke sweep per size (`fleurs_smoke_*`) |
| [configs/languages.yaml](configs/languages.yaml) | FLEURS config → language name, omniASR code, script group |
| [configs/backends.yaml](configs/backends.yaml) | The two backends: `omniasr` (CTC) and `omniasr-llm` |
| [configs/datasets.yaml](configs/datasets.yaml) | The `fleurs` dataset: where the clips are and which column is the reference |
| [docs/methodology.md](docs/methodology.md) | Sampling, quantization details, what is recorded, analysis, test coverage |

A sweep's `languages:` takes a list of FLEURS configs, `all`, or `downloaded` (whatever is already
in `data/fleurs/`).

## Languages

| FLEURS config | Language | omniASR code | Script group |
|---|---|---|---|
| am_et | Amharic | amh_Ethi | ethiopic |
| ar_eg | Egyptian Arabic | arz_Arab | arabic |
| yo_ng | Yoruba | yor_Latn | latin_tone |
| ha_ng | Hausa | hau_Latn | latin_extended |
| ig_ng | Igbo | ibo_Latn | latin_extended |
| wo_sn | Wolof | wol_Latn | latin_extended |
| ff_sn | Fula | ful_Latn | latin_extended |
| sw_ke | Swahili | swh_Latn | latin_plain |
| zu_za | Zulu | zul_Latn | latin_plain |
| lg_ug | Luganda | lug_Latn | latin_plain |
| luo_ke | Dholuo | luo_Latn | latin_plain |
| so_so | Somali | som_Latn | latin_plain |

**Known issue.** CrispASR v0.8.55 ignores the language code for omniASR-LLM: every language gets
the same default language embedding. omniASR-CTC is not affected. See
[docs/methodology.md](docs/methodology.md#languages).

## Tests

```bash
uv run pytest -s                                    # full suite, ~5 min (first run downloads ~2 GB of models)
uv run pytest tests/test_configs_and_results.py     # sweep dry-runs only, seconds
```

The tests use the real CrispASR build and real models. Run steps 1–2 of the Quickstart first.

## Archived Common Voice results

Earlier results on Common Voice 27.0 are kept in `results/cv27/`, with their tables and plots at
the top of `results/`. That dataset has since been withdrawn from the Mozilla Data Collective, so
they can't be reproduced and are kept for reference only.

## Licence and citation

- **Data:** FLEURS is released under [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Audio is never committed to this repo.
- **Models:** the omniASR checkpoints come from Meta's
  [omnilingual-asr](https://github.com/facebookresearch/omnilingual-asr) and are under its licence.
- **Paper:** if you use this code, please cite the Deep Learning Indaba 2027 paper. The citation
  will be added here once it is published.
