# Quantized ASR for African languages on CPU

Code for the Deep Learning Indaba 2027 paper. It measures what GGUF quantization does to
omniASR accuracy and speed on CPU, on Mozilla Common Voice, for the 23 African languages
PazaBench evaluates on Common Voice, with English as a control. All inference runs through
[CrispASR](https://github.com/CrispStrobe/CrispASR).

Each job is one **dataset × language × backend × model** combination. Everything runs on CPU.

| | |
|---|---|
| Models | omniASR-CTC and omniASR-LLM at 300M, 1B, 3B and 7B, plus omniASR-LLM-7B-ZS (facebook checkpoints → GGUF with CrispASR's converters) |
| Levels | F32 (baseline: the released checkpoints' precision), F16, Q8_0, Q5_K, Q4_K, Q3_K, Q2_K (`crispasr-quantize`, from F16) |
| Data | Common Voice Scripted Speech 27.0 test split, from the Mozilla Data Collective |
| Sample | 150 clips per language, fixed-seed random sample (seed 2027), whole split if smaller |
| Runtime | CrispASR v0.8.55, CPU only, session runner (model loaded once, each clip timed) |
| Metrics | WER/CER with bootstrap 95% CIs, paired bootstrap vs F32, RTFx, p50/p90 latency, peak RSS, load time, file size, bits per weight |

## Reproduce the paper

Needs about 30 GB of RAM to convert the 7B checkpoints (they load whole; more for F32), roughly 270 GB of disk
for the three 7B models (more with every size: delete each size's models once its runs are done) and up to ~220 GB for all Common Voice archives (English alone is 95 GB,
Kinyarwanda 61 GB, Swahili 22 GB, Kabyle 19 GB; pass `--delete-archives` to keep only the
extracted clips).

```bash
# 1. Environment and the pinned CrispASR (bin/crispasr, bin/crispasr-quantize, libcrispasr).
#    On Linux install OpenBLAS first (apt-get install -y libopenblas-dev): with only ATLAS or
#    reference BLAS the link fails on an undefined `cblas_sgemm`.
uv sync --group dev
./build_binary.sh
uv pip install -e CrispASR/python
export CRISPASR_LIB_PATH=$PWD/CrispASR/build/src/libcrispasr.$([ "$(uname)" = Darwin ] && echo dylib || echo so)

# 2. Common Voice 27.0. Put MDC_API_KEY=... in .env (never commit it), and accept each
#    dataset's terms in the Mozilla Data Collective web UI first: the API can't, and returns 403.
uv run scripts/download_cv.py --status
uv run scripts/download_cv.py --languages af am ar bas luo dyu eko    
uv run scripts/download_cv.py --languages ha ig kab kln dav rw lg     
uv run scripts/download_cv.py --languages nyu tn sw zgh tig ti tw      
uv run scripts/download_cv.py --languages yo zu en                     

# 3. Keep languages with at least 300 test clips -> configs/languages_selected.yaml
uv run scripts/check_languages.py

# 4. Models: download, convert to F32 and F16 GGUF, quantize F16; logs size and bits/weight to models/models.tsv
#    (default: the three 7B models; --size 300M|1B|3B|7B, a comma list, or all)
scripts/make_models.sh --size all --delete-source

# 5. Smoke test: 5 clips per downloaded language on Q2_K of each model
uv run edge-speech-eval --sweep configs/sweeps/cv27_smoke_7b.yaml
uv run edge-speech-analyze --results-dir results/smoke-7b

# 6. The paper runs (resumable; re-run the same command after an interruption)
#    One sweep per model: cv27_omniasr_{ctc,llm}_{300m,1b,3b,7b}.yaml and cv27_omniasr_llm_7b_zs.yaml
for sweep in configs/sweeps/cv27_omniasr_*.yaml; do uv run edge-speech-eval --sweep "$sweep"; done

# 7. Tables and plots -> results/summary.csv, results/table_model_level_language.{csv,md}, results/plots/
uv run edge-speech-analyze
```

**Download limit:** the Mozilla Data Collective allows **7 dataset downloads per day per
organization**, reset at midnight UTC.
`download_cv.py` skips languages already extracted, stops cleanly on HTTP 429 (keeping any
partial download, which resumes with HTTP Range next time) and prints how many languages are
left. Languages whose terms haven't been accepted are listed and skipped.

Before the 7B runs, the same pipeline can be checked end to end on the 300M models:
`scripts/make_models.sh --size 300M`, then the `cv27_smoke_300m.yaml` sweep
(`cv27_smoke_1b.yaml` and `cv27_smoke_3b.yaml` do the same for 1B and 3B).

## Languages

[configs/languages.yaml](configs/languages.yaml) is keyed by Common Voice locale. The 23
languages come from the PazaBench space's paper-era source (`microsoft/paza-bench` at commit
`7a31ba6`, `src/about.py`). The live space has since added more Common Voice languages.

| Locale | Language | ISO 639-1 | omniASR code |
|---|---|---|---|
| af | Afrikaans | af | afr_Latn |
| am | Amharic | am | amh_Ethi |
| ar | Arabic | ar | arb_Arab |
| bas | Basaa | – | bas_Latn |
| luo | Dholuo | – | luo_Latn |
| dyu | Dioula | – | dyu_Latn |
| eko | Ekoti | – | eko_Latn |
| ha | Hausa | ha | hau_Latn |
| ig | Igbo | ig | ibo_Latn |
| kab | Kabyle | – | kab_Latn |
| kln | Kalenjin | – | kln_Latn |
| dav | Kidaw'ida | – | dav_Latn |
| rw | Kinyarwanda | rw | kin_Latn |
| lg | Luganda | lg | lug_Latn |
| nyu | Nyungwe | – | nyu_Latn |
| tn | Setswana | tn | tsn_Latn |
| sw | Swahili | sw | swh_Latn |
| zgh | Tamazight | – | zgh_Tfng |
| tig | Tigre | – | tig_Ethi |
| ti | Tigrinya | ti | tir_Ethi |
| tw | Twi | tw | twi_Latn |
| yo | Yoruba | yo | yor_Latn |
| zu | Zulu | zu | zul_Latn |
| en | English (control) | en | eng_Latn |

omniASR-LLM conditions on the language, and two codes are not in its `supported_langs`:

- **Twi** runs with `aka_Latn` (Akan).
- **Tamazight** runs without a language code. CrispASR v0.8.55 has no language-free decoding
  path: with no code it conditions on `eng_Latn`. Read Tamazight LLM results with that in mind.

**omniASR-LLM-7B-ZS** (backend `omniasr-llm-zs`) is the zero-shot model, trained to condition on
a few audio/text example pairs from the target language. CrispASR v0.8.55 cannot pass those
examples, so it runs on the audio alone, which is not how the model is meant to be used.

## How it is measured

- **Data.** `cv27` reads `test.tsv` (the `sentence` column is the reference), decodes the MP3
  and resamples it to 16 kHz mono. Clips are sorted by file name, shuffled once with a fixed
  seed per language, and the first N are used, so a 5-clip sample is a subset of the 150-clip
  one. Every job writes the chosen clip ids to
  `results/cv27/{locale}/clips.seed{seed}.n{N}.tsv` (for the appendix).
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
| [configs/languages.yaml](configs/languages.yaml) | Common Voice locale → name, ISO 639-1, omniASR code, space-delimited |
| [configs/backends.yaml](configs/backends.yaml) | `omniasr` (CTC), `omniasr-llm` and `omniasr-llm-zs`: language code style, aliases, default options |
| [configs/datasets.yaml](configs/datasets.yaml) | dataset adapters (`cv27`: local Common Voice extract in `data/cv27/`) |
| `configs/languages_selected.yaml` | written by `scripts/check_languages.py`; used by `languages: selected` |
| [configs/sweeps/](configs/sweeps/) | what to run: one sweep per model (9) and a smoke sweep per size |

Sweep `languages:` takes a list of locales, `all`, `selected` (the 300-clip rule) or
`downloaded` (whatever is in `data/cv27/`).

Models are `path: models/x.gguf` (a local file) or `hf: owner/repo:file` (a file in a
Hugging Face repo).

Runners:

- `cli` runs one crispasr process per batch. Its timings include one model load per batch.
- `session` keeps the model loaded through the Python bindings and times each utterance
  separately. It doesn't support `vad`, `chunk_seconds` or `extra_args`.

## Results

```
results/{dataset}/{locale}/{backend}/{model}.jsonl          one record per utterance, full metadata
results/{dataset}/{locale}/{backend}/{model}.summary.json   corpus metrics for the job
results/{dataset}/{locale}/{backend}/{model}.errors.jsonl   failed samples
```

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
uv run pytest tests/test_pipeline.py -s           # end-to-end on the Common Voice fixture
uv run pytest --cov=edge_speech --cov-report=term-missing   # with line coverage
```

What each file covers:

- [tests/test_transcription.py](tests/test_transcription.py): transcribes
  [tests/data/jfk.wav](tests/data/jfk.wav) with omniASR-CTC-300M and omniASR-LLM-300M (Q4_K)
  through both runners (`cli`, `session`), on CPU.
- [tests/test_pipeline.py](tests/test_pipeline.py): the paper pipeline end to end on
  [tests/data/cv27/](tests/data/cv27/), a three-clip Common Voice-format fixture (48 kHz MP3s
  cut from jfk.wav, so decoding and resampling run):
  - the fixed-seed sample is reproducible, smaller samples are prefixes of larger ones, and a
    split smaller than the cap is used whole;
  - `scripts/check_languages.py` writes `languages_selected.yaml`;
  - `scripts/download_cv.py --status` runs without an API key;
  - `edge-speech-eval` runs omniASR-CTC-300M at F16 and Q4_K (session) and Q4_K (cli), writes
    records, summaries with peak RSS and bits per weight, and the clip list; a second run
    resumes with nothing to do; `edge-speech-analyze` writes the summary CSV and the
    model × level × language table, with Q4_K paired against its F16 baseline.
- [tests/test_configs_and_results.py](tests/test_configs_and_results.py): dry-runs every sweep in
  `configs/sweeps/`.

Not covered by the suite: downloading from the Mozilla Data Collective (needs your API key and
uses the daily quota; check it with a one-language run such as
`uv run scripts/download_cv.py --languages zgh`, 44 MB) and `scripts/make_models.sh` (multi-GB;
check it with `scripts/make_models.sh --size 300M ctc`, a 1.3 GB checkpoint).

GitHub Actions ([.github/workflows/tests.yml](.github/workflows/tests.yml)) builds the pinned
crispasr and runs the suite on Python 3.12.
