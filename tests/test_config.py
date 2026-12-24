from pathlib import Path

from directorx.bootstrap import create_narration_agent, create_sound_agent
from directorx.config import AppConfig
from directorx.services.providers import DirectoryMusicLibrary, EdgeSpeechTTS
from directorx.services.sound import LocalClapAudioTextEmbeddingProvider


def test_project_config_loads_from_one_entrypoint() -> None:
    config = AppConfig.load(Path("config.toml"))

    assert config.vlm.provider == "openai-compatible"
    assert config.vlm.model == "Qwen/Qwen3-VL-8B-Instruct"
    assert config.vlm.max_vlm_frames_per_scene == 8
    assert config.scene_grouping.model == "clip-ViT-B-32"
    assert config.scene_grouping.similarity_threshold == 0.8
    assert config.scene_grouping.max_scene_duration_s == 15.0
    assert config.llm.screenwriter_model == "deepseek-ai/DeepSeek-V3.2"
    assert config.llm.api_key_env == "LLM_API_KEY"
    assert config.vlm.api_key_env == "VLM_API_KEY"
    assert config.transcription.provider == "auto"
    assert config.grounding.candidate_limit == 4
    assert config.grounding.coarse_fps == 1
    assert config.grounding.refine_fps == 6
    assert config.sound.embedding_model == "laion/larger_clap_music"
    assert config.sound.analysis_windows_per_track == 3
    assert config.review.max_frames == 12
    assert config.review.deterministic_checks is True
    assert config.review.black_frame_min_duration_s == 0.2
    assert config.review.silence_noise_db == -50.0
    assert config.resolve(config.paths.artifacts_dir).name == "artifacts"
    assert config.paths.media_dir == Path("media")
    assert config.render.dimensions == (1920, 1080)

    narration = create_narration_agent(config)
    assert isinstance(narration.tts, EdgeSpeechTTS)
    assert config.tts.model_dump() == {
        "provider": "edge",
        "language": "zh-CN",
        "voice": None,
        "rate": None,
    }
    assert narration.auto_voice is True
    assert len(narration.tts.voice_profiles()) == 5
    assert config.render.subtitle_font is None
    assert "Hiragino Sans GB" in config.render.subtitle_font_fallbacks

    sound = create_sound_agent(config)
    assert isinstance(sound.music_library, DirectoryMusicLibrary)
    assert isinstance(sound.embedding_provider, LocalClapAudioTextEmbeddingProvider)
    assert sound.embedding_provider.model_name == "laion/larger_clap_music"
    assert sound.analysis_window_s == 10
