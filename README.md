# Quantized ASR for African languages on CPU

Code for the Deep Learning Indaba 2027 paper. It measures what GGUF quantization does to
omniASR accuracy and speed on CPU, on Mozilla Common Voice, for the 23 African languages
PazaBench evaluates on Common Voice, with English as a control. All inference runs through
[CrispASR](https://github.com/CrispStrobe/CrispASR).

Each job is one **dataset × language × backend × model** combination.

## Setup

```bash
uv sync --group dev
./build_binary.sh                      # clones and builds CrispASR (pinned), installs bin/crispasr
uv pip install -e CrispASR/python      # Python bindings, for runner: session
export CRISPASR_LIB_PATH=$PWD/CrispASR/build/src/libcrispasr.dylib   # .so on Linux
```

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

## Configuration

| File | Purpose |
|---|---|
| [configs/languages.yaml](configs/languages.yaml) | Common Voice locale → name, ISO 639-1, omniASR code, space-delimited |
| [configs/backends.yaml](configs/backends.yaml) | `whisper`, `omniasr` (CTC), `omniasr-llm`: language code style, aliases, default options |
| [configs/datasets.yaml](configs/datasets.yaml) | local dataset adapters |
| [configs/sweeps/](configs/sweeps/) | what to run |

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

```bash
uv run pytest -s
```

The tests use the real crispasr build and a real model; nothing is faked, and a missing build
fails the suite.

- [tests/test_transcription.py](tests/test_transcription.py) transcribes
  [tests/data/jfk.wav](tests/data/jfk.wav) with whisper `ggml-tiny.en` through each runner.
- [tests/test_configs_and_results.py](tests/test_configs_and_results.py) dry-runs every sweep in
  `configs/sweeps/`.

GitHub Actions ([.github/workflows/tests.yml](.github/workflows/tests.yml)) builds the pinned
crispasr and runs the suite on Python 3.12.
