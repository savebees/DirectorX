from pathlib import Path

import pytest

from directorx.core.models import NarrationDelivery
from directorx.services import providers
from directorx.services.providers import EdgeSpeechTTS


def test_edge_tts_retries_transient_failures(monkeypatch, tmp_path: Path) -> None:
    attempts = 0
    tts = EdgeSpeechTTS(max_retries=2, retry_delay_s=0)

    def synthesize(_text: str, output_path: Path) -> None:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise ConnectionError("temporary outage")
        output_path.write_bytes(b"wav")

    monkeypatch.setattr(tts, "_edge_tts", synthesize)
    monkeypatch.setattr(providers, "_probe_duration", lambda _path: 1.25)

    duration = tts._synthesize_sync("hello", tmp_path / "speech.wav")

    assert attempts == 3
    assert duration == 1.25


def test_edge_tts_raises_after_retry_budget(monkeypatch, tmp_path: Path) -> None:
    attempts = 0
    tts = EdgeSpeechTTS(max_retries=1, retry_delay_s=0)

    def synthesize(_text: str, _output_path: Path) -> None:
        nonlocal attempts
        attempts += 1
        raise ConnectionError("still unavailable")

    monkeypatch.setattr(tts, "_edge_tts", synthesize)

    with pytest.raises(ConnectionError, match="still unavailable"):
        tts._synthesize_sync("hello", tmp_path / "speech.wav")

    assert attempts == 2


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_retries": -1}, "max_retries"),
        ({"retry_delay_s": -1}, "retry_delay_s"),
    ],
)
def test_edge_tts_rejects_invalid_retry_settings(kwargs, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        EdgeSpeechTTS(**kwargs)


def test_edge_tts_formats_prosody_controls() -> None:
    tts = EdgeSpeechTTS(rate=165, pitch_hz=-10, volume_percent=5)

    assert tts._edge_rate() == "-11%"
    assert tts._edge_pitch() == "-10Hz"
    assert tts._edge_volume() == "+5%"


def test_edge_tts_offers_english_voice_profiles_and_rejects_unknown_languages() -> None:
    english = EdgeSpeechTTS(language="en-US")

    profiles = english.voice_profiles()

    assert profiles
    assert profiles[0].voice_id.startswith("en-US-")
    assert any("neutral" in profile.traits for profile in profiles)
    with pytest.raises(ValueError, match=r"set \[tts\] voice"):
        EdgeSpeechTTS(language="fr-FR").voice_profiles()


def test_edge_tts_keeps_a_manually_configured_voice_and_rate() -> None:
    tts = EdgeSpeechTTS(voice="en-US-AriaNeural", rate=150, language="en-US")

    assert tts.voice == "en-US-AriaNeural"
    assert tts.rate == 150


def test_edge_tts_configures_an_agent_selected_delivery() -> None:
    provider = EdgeSpeechTTS(language="zh-CN")
    delivery = NarrationDelivery(
        voice_id="zh-CN-YunyangNeural",
        display_name="云扬",
        rate=160,
        pitch_hz=-10,
        volume_percent=0,
        matched_traits=["dark", "mysterious"],
        rationale="Matched a dark mystery.",
    )

    configured = provider.configure(delivery)

    assert configured.voice == "zh-CN-YunyangNeural"
    assert configured.rate == 160
    assert configured.pitch_hz == -10
    assert configured is not provider
