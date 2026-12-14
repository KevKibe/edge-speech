# Methodology

This file records how the measurements are made and what the test suite covers. For setup and commands, see the [README](../README.md).

## Setup

Each job is one **dataset × language × backend × model** combination. Everything runs on CPU.

| | |
|---|---|
| Models | omniASR-CTC and omniASR-LLM at 300M, 1B, 3B and 7B (facebook checkpoints → GGUF with CrispASR's converters) |
| Levels | F32 (baseline: the released checkpoints' precision), F16, Q8_0, Q5_K, Q4_K, Q3_K, Q2_K (`crispasr-quantize`, from F16). 3B skips F16; 7B runs F32, Q8_0, Q4_K, Q3_K |
| Data | [FLEURS](https://huggingface.co/datasets/google/fleurs) test split (`google/fleurs`, CC-BY 4.0), `raw_transcription` as the reference |
| Sample | 100 distinct sentences per language, one recording each, fixed-seed random sample (seed 2027) |
| Runtime | CrispASR v0.8.55, CPU only, session runner (model loaded once, each clip timed) |
| Metrics | WER/CER with bootstrap 95% CIs, paired bootstrap vs F32, RTFx, p50/p90 latency, peak RSS, load time, file size, bits per weight |

## Data and sampling

- `scripts/download_fleurs.py` fetches from `google/fleurs` at a pinned revision with
  `hf_hub_download`. The repo's loading script is not used.
  - It extracts only the sampled wavs and deletes each archive afterwards (`--keep-archives`
    keeps them).
  - It skips languages that are complete and resumes interrupted downloads.
- The `fleurs` adapter reads `test.tsv` and the 16 kHz wavs. `test.tsv` has no header; its columns
  are id, file_name, raw_transcription, transcription, chars, num_samples and gender.
- FLEURS has several recordings of most sentences, so the sample keeps one per sentence id.
  - A fixed-seed RNG per language picks one recording of each sentence, then shuffles the
    sentences once. The first N are used.
  - So a 5-clip sample is a subset of the 100-clip one, and no sentence appears twice.
- Every job writes the chosen clips (idx, file_name, sentence_id, duration_s) to
  `results/fleurs/{config}/clips.seed{seed}.n{N}.tsv`.

## Languages

Every omniASR code in [configs/languages.yaml](../configs/languages.yaml) is in omnilingual-asr's
`supported_langs` (`models/wav2vec2_llama/lang_ids.py`, checked at
`facebookresearch/omnilingual-asr@a7fb360`).

FLEURS `ff_sn` is Senegal Pulaar, and `ful_Latn` is the Fula macrolanguage code. `fuc_Latn` (Pulaar)
is also in `supported_langs`.

**Language conditioning in CrispASR v0.8.55.** omniASR-LLM is meant to condition on the language
code, but it doesn't here:

- CrispASR's converter writes placeholder names (`lang_0`, `lang_1`, ...) into the GGUF's
  `omniasr.lang_codes`. The published `cstr` GGUFs have them too.
- The runtime matches `-l` against those names. No real code matches, so every language gets the
  default embedding (index 417), and no error is raised.

Read omniASR-LLM results with this in mind. omniASR-CTC does not use language codes and is not
affected.

## Inference and quantization

- **CPU only.** The CLI gets `-ng`, and the session opens with `use_gpu=False`.
  - The CLI is also given `--lid-backend off` and `--punc-model none`.
  - Without them, crispasr loads a separate language-ID model when no language is given, and a
    punctuation restorer for CTC backends. Both would count towards time and memory.
- **Mixed-precision levels.** By default, `crispasr-quantize` keeps some omniASR-CTC tensors at
  F16 "to prevent CTC drift": encoder layers 0–3, the positional convolution and the projection.
  - `CRISPASR_OMNIASR_QUANT_ALL=1` turns that off, but the paper uses the default.
  - So each level is mixed precision. `models/models.tsv` gives each file's real bits per weight
    and its mix of tensor types. For example, omniASR-CTC-300M "Q2_K" is 5.27 bits/weight.
- **F32 conversion.** `scripts/convert_omniasr.py` runs CrispASR's converter unchanged, with
  three differences:
  - It memory-maps the checkpoint.
  - It converts each tensor only as it is written.
  - For F32 output, it switches the weight branch from F16 to F32.

  This keeps conversion to a few GB of RAM.
- **No importance matrix.** `crispasr-quantize` accepts `--imatrix`, but CrispASR v0.8.55's
  omniasr backend never installs the imatrix collector. So there is no Q4_K+imatrix variant.
- **One runner throughout.** The CLI and session runners use slightly different CPU code paths
  (the CLI build also links BLAS), so their transcripts can differ.
  - On 20 Hausa clips, omniASR-CTC-300M gave different transcripts on 3 clips at F16 and 10 at
    Q2_K.
  - Every paper sweep uses the session runner, and each level is compared with the F32 baseline
    from the same runner.
- **Runners.**
  - `cli` runs one crispasr process per batch, so its timings include one model load per batch.
  - `session` keeps the model loaded through the Python bindings and times each utterance
    separately. It doesn't support `vad`, `chunk_seconds` or `extra_args`.

## What is recorded

- **Per record:** reference, prediction, utterance WER/CER, duration, latency, model file size,
  parameters and bits per weight, CPU model, physical/logical cores, threads, crispasr version,
  git commit, sample seed.
- **Per job** (`*.summary.json`): corpus WER/CER, RTF/RTFx, p50/p90 latency, model load time and
  peak RSS.
  - Peak RSS is the crispasr process's own maximum (`os.wait4`).
  - For the CLI runner it is the largest batch process.
  - For the session runner it is one untimed crispasr CLI process on the 3 s warm-up clip. The
    session's own process can't be used: it is Python, whose RSS also counts the interpreter and
    earlier jobs.
- **Resuming.** Finished samples are skipped and failed samples are retried. Resuming into results
  made with different settings is refused; `--overwrite` starts over.

## Scoring and analysis

- Reference and prediction both go through
  [normalize.py](../src/edge_speech/normalize.py). It applies NFKC and lowercasing, removes
  bracketed tags, and strips punctuation and symbols. Diacritics and other combining marks are
  kept.
- WER and CER are corpus-level: total errors ÷ total reference words or characters.
- `edge-speech-analyze` computes the following:
  - bootstrap 95% CIs over utterances (1,000 resamples, fixed seed);
  - a paired bootstrap of each level against the same model's F32 on the same clips (delta,
    95% CI, two-sided p). F16 is the baseline when a model has no F32 run; the `baseline_level`
    column says which;
  - the model × level × language table.
- It reads and writes one dataset's directory (`--dataset`, by default the only entry in
  `datasets.yaml`), so the archived `results/cv27/` is left alone.

## Tests

Every test uses the real crispasr build and real omniASR models. Nothing is faked, and a missing
build fails the suite rather than skipping. The first run downloads about 2 GB of models from
Hugging Face (`cstr/omniASR-CTC-300M-v2-GGUF`, `cstr/omniasr-llm-300m-v2-GGUF`).

- [test_transcription.py](../tests/test_transcription.py) transcribes `tests/data/jfk.wav` with
  omniASR-CTC-300M and omniASR-LLM-300M (Q4_K) through both runners.
- [test_pipeline.py](../tests/test_pipeline.py) runs the pipeline end to end on
  `tests/data/fleurs/`.
  - The fixture is in FLEURS format: three 16 kHz wavs cut from jfk.wav, two of them recordings of
    the same sentence.
  - It checks sampling, `download_fleurs.py --status`, archive extraction, evaluation, resuming
    and analysis.
- [test_configs_and_results.py](../tests/test_configs_and_results.py) dry-runs every sweep.

The suite does not cover the following, so check them by hand:

- Downloading FLEURS from Hugging Face. Try `uv run scripts/download_fleurs.py --languages luo_ke`,
  a 186 MB archive.
- `scripts/make_models.sh`. Try `scripts/make_models.sh --size 300M ctc`, a 1.3 GB checkpoint.

GitHub Actions ([tests.yml](../.github/workflows/tests.yml)) builds the pinned crispasr and runs the
suite on Python 3.12.
