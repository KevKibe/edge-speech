"""Transcribe tests/data/jfk.wav with a small whisper ggml model through each runner."""

import soundfile as sf
from huggingface_hub import hf_hub_download

from conftest import AUDIO_FILE, CRISP_BIN, LIB_PATH, WHISPER_FILE, WHISPER_REPO
from edge_speech.config import RunOptions
from edge_speech.runners import CliTranscriber, SessionTranscriber, Utterance, model_cli_args


def _utterance() -> Utterance:
    audio, sampling_rate = sf.read(AUDIO_FILE, dtype="float32")
    return Utterance(audio, sampling_rate)


def _model() -> str:
    return hf_hub_download(repo_id=WHISPER_REPO, filename=WHISPER_FILE)


def _check(transcriber) -> None:
    with transcriber:
        transcriber.warmup()
        assert transcriber.version()
        (transcript,) = transcriber.transcribe_batch([_utterance()])
    print(f"\n{type(transcriber).__name__}: {transcript.text!r} ({transcript.latency:.3f}s)")
    assert transcript.error is None, transcript.error
    assert transcript.text


def test_cli_runner() -> None:
    _check(CliTranscriber(
        crisp_bin=CRISP_BIN, backend="whisper", model_args=model_cli_args(_model()), language="en",
        options=RunOptions(),
    ))


def test_session_runner() -> None:
    _check(SessionTranscriber(
        model_path=_model(), backend="whisper", language="en", options=RunOptions(), lib_path=str(LIB_PATH),
    ))
