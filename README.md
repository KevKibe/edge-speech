# Quantized ASR for African languages on CPU

Code for the Deep Learning Indaba 2027 paper. It measures what GGUF quantization does to
omniASR accuracy and speed on CPU, on the FLEURS test split, for 12 African languages across
five script groups. All inference runs through [CrispASR](https://github.com/CrispStrobe/CrispASR).

Earlier Common Voice 27.0 results (withdrawn from the Mozilla Data Collective) are kept in
`results/cv27/`, with the tables and plots made from them at the top of `results/`, for reference.

Each job is one **dataset × language × backend × model** combination. Everything runs on CPU.

| | |
|---|---|
| Models | omniASR-CTC and omniASR-LLM at 300M, 1B, 3B and 7B (facebook checkpoints → GGUF with CrispASR's converters) |
| Levels | F32 (baseline: the released checkpoints' precision), F16, Q8_0, Q5_K, Q4_K, Q3_K, Q2_K (`crispasr-quantize`, from F16). 3B skips F16; 7B runs F32, Q8_0, Q4_K, Q3_K |
| Data | [FLEURS](https://huggingface.co/datasets/google/fleurs) test split (`google/fleurs`, CC-BY 4.0), `raw_transcription` as the reference |
| Sample | 100 distinct sentences per language, one recording each, fixed-seed random sample (seed 2027) |
| Runtime | CrispASR v0.8.55, CPU only, session runner (model loaded once, each clip timed) |
| Metrics | WER/CER with bootstrap 95% CIs, paired bootstrap vs F32, RTFx, p50/p90 latency, peak RSS, load time, file size, bits per weight |

## Reproduce the paper

Needs about 30 GB of RAM to convert the 7B checkpoints (they load whole; more for F32), roughly 190 GB of disk
for the two 7B models (more with every size: delete each size's models once its runs are done) and
about 6 GB of FLEURS downloads, one archive (at most 0.8 GB) at a time. Only the sampled clips are
kept, about 1 GB for all 12 languages.

```bash
# 1. Environment and the pinned CrispASR (bin/crispasr, bin/crispasr-quantize, libcrispasr).
#    On Linux install OpenBLAS first (apt-get install -y libopenblas-dev): with only ATLAS or
#    reference BLAS the link fails on an undefined `cblas_sgemm`.
uv sync --group dev
./build_binary.sh
uv pip install -e CrispASR/python
export CRISPASR_LIB_PATH=$PWD/CrispASR/build/src/libcrispasr.$([ "$(uname)" = Darwin ] && echo dylib || echo so)

# 2. FLEURS: test.tsv and the 100 sampled wavs per language -> data/fleurs/{config}/ (no API key)
uv run scripts/download_fleurs.py
uv run scripts/download_fleurs.py --status          # clips and hours per language

# 3. Models: download, convert to F32 and F16 GGUF, quantize F16; logs size and bits/weight to models/models.tsv
#    (default: the two 7B models; --size 300M|1B|3B|7B, a comma list, or all)
scripts/make_models.sh --size all --delete-source

# 4. Smoke test: 5 clips per downloaded language on Q2_K of each model
uv run edge-speech-eval --sweep configs/sweeps/fleurs_smoke_7b.yaml
uv run edge-speech-analyze --results-dir results/smoke-7b

# 5. The paper runs (resumable; re-run the same command after an interruption)
#    One sweep per model: fleurs_omniasr_{ctc,llm}_{300m,1b,3b,7b}.yaml
for sweep in configs/sweeps/fleurs_omniasr_*.yaml; do uv run edge-speech-eval --sweep "$sweep"; done

# 6. Tables and plots -> results/fleurs/summary.csv, results/fleurs/table_model_level_language.{csv,md}, results/fleurs/plots/
uv run edge-speech-analyze
```

`download_fleurs.py` fetches from `google/fleurs` at a pinned revision with `hf_hub_download`
(the repo's loading script is not used). It skips languages whose sampled clips are all present,
resumes interrupted downloads, and deletes each archive once its clips are extracted
(`--keep-archives` keeps them).

Before the 7B runs, the same pipeline can be checked end to end on the 300M models:
`scripts/make_models.sh --size 300M`, then the `fleurs_smoke_300m.yaml` sweep
(`fleurs_smoke_1b.yaml` and `fleurs_smoke_3b.yaml` do the same for 1B and 3B).

## Languages

[configs/languages.yaml](configs/languages.yaml) is keyed by FLEURS config. Every omniASR code is
in omnilingual-asr's `supported_langs` (`models/wav2vec2_llama/lang_ids.py`, checked at
`facebookresearch/omnilingual-asr@a7fb360`).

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

FLEURS `ff_sn` is Senegal Pulaar; `ful_Latn` is the Fula macrolanguage code. `fuc_Latn` (Pulaar)
is also in `supported_langs`.

**Language conditioning in CrispASR v0.8.55.** omniASR-LLM is meant to condition on the
language code. CrispASR's converter writes placeholder names (`lang_0`, `lang_1`, ...) into the
GGUF's `omniasr.lang_codes` (the published `cstr` GGUFs have them too), and the runtime matches
`-l` against those names. No real code matches, so every language gets the default embedding
(index 417) with no error. Read omniASR-LLM results with that in mind.

## How it is measured

- **Data.** The `fleurs` adapter reads `test.tsv` (no header: id, file_name,
  raw_transcription, transcription, chars, num_samples, gender) and the 16 kHz wavs.
  `raw_transcription` is the reference. FLEURS has several recordings of most sentences, so
  the sample keeps one per sentence id: a fixed-seed RNG per language picks one recording of
  each sentence, then shuffles the sentences once, and the first N are used. A 5-clip sample is
  a subset of the 100-clip one, and no sentence appears twice. Every job writes the chosen clips
  (idx, file_name, sentence_id, duration_s) to
  `results/fleurs/{config}/clips.seed{seed}.n{N}.tsv` (for the appendix).
- **CPU only.** The CLI gets `-ng`; the session opens with `use_gpu=False`. The CLI is also
  given `--lid-backend off` and `--punc-model none`: otherwise crispasr loads a separate
  language-ID model when no language is given, and a punctuation restorer for CTC backends,
  both of which would count towards time and memory.
- **Quantization.** `crispasr-quantize` keeps some omniASR-CTC tensors at F16 by default
  (encoder layers 0–3, the positional convolution and the projection, "to prevent CTC drift";
  `CRISPASR_OMNIASR_QUANT_ALL=1` turns that off). The paper uses the default, so the levels are
  mixed precision: `models/models.tsv` gives each file's real bits per weight and tensor-type
  mix (e.g. omniASR-CTC-300M "Q2_K" is 5.27 bits/weight).
- **One runner throughout.** The CLI and session runners use slightly different CPU code paths
  (the CLI build also links BLAS), so their transcripts can differ: on 20 Hausa clips,
  omniASR-CTC-300M differed on 3 clips at F16 and 10 at Q2_K. Every paper sweep uses the
  session runner, and each level is compared with the F32 baseline from the same runner.
  The CLI runner passes audio as float32 WAV, so it gets the same samples as the session.
- **No importance matrix.** `crispasr-quantize` accepts `--imatrix`, but CrispASR v0.8.55's
  omniasr backend never installs the imatrix collector, so none can be produced for these
  models and there is no Q4_K+imatrix variant.
- **Per record:** reference, prediction, utterance WER/CER, duration, latency, model file
  size, parameters and bits per weight, CPU model, physical/logical cores, threads, crispasr
  version, git commit, sample seed.
- **Per job** (`*.summary.json`): corpus WER/CER, RTF/RTFx, p50/p90 latency (session runner),
  model load time (session open), peak RSS. Peak RSS is the crispasr process's own maximum
  (`os.wait4`): for the CLI runner the largest batch process, for the session runner one
  untimed crispasr CLI process on the 3 s warm-up clip (the session lives inside Python,
  whose RSS also counts the interpreter and earlier jobs).
- **Analysis** (`edge-speech-analyze`): bootstrap 95% CIs over utterances (1,000 resamples,
  fixed seed); a paired bootstrap of each level against the same model's F32 on the same clips
  (delta, 95% CI, two-sided p; F16 when the model has no F32 run, see the `baseline_level` column); and the model × level × language table.

## Configuration

| File | Purpose |
|---|---|
| [configs/languages.yaml](configs/languages.yaml) | FLEURS config → name, omniASR code, script group, space-delimited |
| [configs/backends.yaml](configs/backends.yaml) | `omniasr` (CTC) and `omniasr-llm`: language code style, default options |
| [configs/datasets.yaml](configs/datasets.yaml) | dataset adapters (`fleurs`: the sampled clips in `data/fleurs/`) |
| [configs/sweeps/](configs/sweeps/) | what to run: one sweep per model (8) and a smoke sweep per size |

Sweep `languages:` takes a list of FLEURS configs, `all` or `downloaded` (whatever is in
`data/fleurs/`). A run without `dataset:` uses the only entry in `datasets.yaml`.

Models are `path: models/x.gguf` (a local file) or `hf: owner/repo:file` (a file in a
Hugging Face repo).

Runners:

- `cli` runs one crispasr process per batch. Its timings include one model load per batch.
- `session` keeps the model loaded through the Python bindings and times each utterance
  separately. It doesn't support `vad`, `chunk_seconds` or `extra_args`.

## Results

```
results/{dataset}/{config}/{backend}/{model}.jsonl          one record per utterance, full metadata
results/{dataset}/{config}/{backend}/{model}.summary.json   corpus metrics for the job
results/{dataset}/{config}/{backend}/{model}.errors.jsonl   failed samples
results/{dataset}/summary.csv, table_model_level_language.{csv,md}, plots/   edge-speech-analyze
```

`edge-speech-analyze` reads and writes one dataset's directory (`--dataset`, by default the only
entry in `datasets.yaml`), so the archived `results/cv27/` is left alone.

Runs resume: finished samples are skipped, and failed samples are retried. Resuming into
results made with different settings is refused; pass `--overwrite` to start over.

Scoring: reference and prediction both go through [normalize.py](src/edge_speech/normalize.py)
(NFKC, lowercase, bracketed tags removed, punctuation and symbols stripped, diacritics and
other combining marks kept). WER and CER are corpus-level: total errors ÷ total reference
words or characters.

## Tests

Every test uses the real crispasr build and real omniASR models; nothing is faked, and a missing
build fails the suite (it never skips). The first run downloads about 2 GB of models from
Hugging Face (`cstr/omniASR-CTC-300M-v2-GGUF`, `cstr/omniasr-llm-300m-v2-GGUF`); later runs
use the cache.

Steps:

```bash
# 1. Once: build the pinned CrispASR and install the Python bindings
uv sync --group dev
./build_binary.sh
uv pip install -e CrispASR/python     # re-run this after any `uv sync`, which removes it

# 2. Every run: point the session runner at the library, then run the suite (~5 min)
export CRISPASR_LIB_PATH=$PWD/CrispASR/build/src/libcrispasr.$([ "$(uname)" = Darwin ] && echo dylib || echo so)
uv run pytest -s

# Quicker subsets
uv run pytest tests/test_configs_and_results.py   # sweep dry-runs only (seconds, no models)
uv run pytest tests/test_pipeline.py -s           # end-to-end on the FLEURS-format fixture
uv run pytest --cov=edge_speech --cov-report=term-missing   # with line coverage
```

What each file covers:

- [tests/test_transcription.py](tests/test_transcription.py): transcribes
  [tests/data/jfk.wav](tests/data/jfk.wav) with omniASR-CTC-300M and omniASR-LLM-300M (Q4_K)
  through both runners (`cli`, `session`), on CPU.
- [tests/test_pipeline.py](tests/test_pipeline.py): the paper pipeline end to end on
  [tests/data/fleurs/](tests/data/fleurs/), a FLEURS-format fixture: a header-less `test.tsv` and
  three 16 kHz wavs cut from jfk.wav (no FLEURS audio), two of them recordings of the same sentence:
  - the fixed-seed sample is reproducible, smaller samples are prefixes of larger ones, each
    sentence appears once, and a split smaller than the cap is used whole;
  - `scripts/download_fleurs.py --status` runs offline, and archive extraction keeps only the
    sampled clips;
  - `edge-speech-eval` runs omniASR-CTC-300M at F16 and Q4_K (session) and Q4_K (cli), writes
    records, summaries with peak RSS and bits per weight, and the clip list; a second run
    resumes with nothing to do; `edge-speech-analyze` writes the summary CSV and the
    model × level × language table, with Q4_K paired against its F16 baseline.
- [tests/test_configs_and_results.py](tests/test_configs_and_results.py): dry-runs every sweep in
  `configs/sweeps/`.

Not covered by the suite: downloading from Hugging Face (check it with a one-language run such
as `uv run scripts/download_fleurs.py --languages luo_ke`, a 186 MB archive) and `scripts/make_models.sh` (multi-GB;
check it with `scripts/make_models.sh --size 300M ctc`, a 1.3 GB checkpoint).

GitHub Actions ([.github/workflows/tests.yml](.github/workflows/tests.yml)) builds the pinned
crispasr and runs the suite on Python 3.12.
