"""Transcribe tests/data/jfk.wav through each runner with whisper tiny.en and the smallest omniASR models."""

import pytest
import soundfile as sf
from huggingface_hub import hf_hub_download

from conftest import AUDIO_FILE, CRISP_BIN, LIB_PATH
from edge_speech.config import RunOptions
from edge_speech.runners import CliTranscriber, SessionTranscriber, Utterance, model_cli_args

# backend, language code, Hugging Face repo, file
MODELS = {
    "whisper-tiny.en": ("whisper", "en", "ggerganov/whisper.cpp", "ggml-tiny.en.bin"),
    "omniasr-ctc-300m": ("omniasr", "eng_Latn", "cstr/omniASR-CTC-300M-v2-GGUF", "omniasr-ctc-300m-v2-q4_k.gguf"),
    "omniasr-llm-300m": ("omniasr-llm", "eng_Latn", "cstr/omniasr-llm-300m-v2-GGUF", "omniasr-llm-300m-v2-q4_k.gguf"),
}


def _utterance() -> Utterance:
    audio, sampling_rate = sf.read(AUDIO_FILE, dtype="float32")
    return Utterance(audio, sampling_rate)


def _transcriber(model: str, runner: str):
    backend, language, repo, file = MODELS[model]
    path = hf_hub_download(repo_id=repo, filename=file)
    if runner == "cli":
        return CliTranscriber(
            crisp_bin=CRISP_BIN, backend=backend, model_args=model_cli_args(path), language=language,
            options=RunOptions(),
        )
    return SessionTranscriber(
        model_path=path, backend=backend, language=language, options=RunOptions(), lib_path=str(LIB_PATH),
    )


@pytest.mark.parametrize("runner", ["cli", "session"])
@pytest.mark.parametrize("model", MODELS)
def test_transcribe(model: str, runner: str) -> None:
    with _transcriber(model, runner) as transcriber:
        transcriber.warmup()
        assert transcriber.version()
        (transcript,) = transcriber.transcribe_batch([_utterance()])
    print(f"\n{model}/{runner}: {transcript.text!r} ({transcript.latency:.3f}s)")
    assert transcript.error is None, transcript.error
    assert transcript.text
