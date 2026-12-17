"""Settings, read from environment variables (the bot loads .env first)."""

import os
from dataclasses import dataclass, field
from pathlib import Path


def _int(name, default):
    return int(os.environ.get(name, default))


def _float(name, default):
    return float(os.environ.get(name, default))


@dataclass
class Settings:
    # Reader: "ocr" (free offline RapidOCR), "gemini", or "stub" (tests only)
    llm_provider: str = field(default_factory=lambda: os.environ.get("LLM_PROVIDER", "ocr"))
    ocr_min_score: float = field(default_factory=lambda: _float("OCR_MIN_SCORE", 0.62))
    gemini_api_key: str = field(default_factory=lambda: os.environ.get("GEMINI_API_KEY", "").strip())
    gemini_model: str = field(default_factory=lambda: os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"))
    llm_batch_panels: int = field(default_factory=lambda: _int("LLM_BATCH_PANELS", 30))

    # "dialogue": voice the text already in the bubbles, translated (default)
    # "recap": Gemini writes its own retelling of the chapter
    mode: str = field(default_factory=lambda: os.environ.get("VIDEO_MODE", "dialogue"))
    include_sfx: bool = field(default_factory=lambda: os.environ.get("INCLUDE_SFX", "0") in ("1", "true", "yes"))

    # Translation: "local_llm" (Qwen GPU), "google" (free), "google_cloud" (key), "none", "stub"
    translate_provider: str = field(default_factory=lambda: os.environ.get("TRANSLATE_PROVIDER", "google"))
    local_llm_model: str = field(default_factory=lambda: os.environ.get("LOCAL_LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct"))
    translate_source: str = field(default_factory=lambda: os.environ.get("TRANSLATE_SOURCE", "auto"))
    translate_target: str = field(default_factory=lambda: os.environ.get("TRANSLATE_TARGET", "hi"))
    google_translate_key: str = field(default_factory=lambda: os.environ.get("GOOGLE_TRANSLATE_API_KEY", "").strip())

    # Voice: "chatterbox" (local expressive GPU TTS), "edge", or "stub" (tests only)
    tts_provider: str = field(default_factory=lambda: os.environ.get("TTS_PROVIDER", "edge"))
    tts_exaggeration: float = field(default_factory=lambda: _float("TTS_EXAGGERATION", 0.7))
    tts_cfg_weight: float = field(default_factory=lambda: _float("TTS_CFG_WEIGHT", 0.35))
    voice_ref_audio: str = field(default_factory=lambda: os.environ.get("VOICE_REF_AUDIO", "").strip())
    voice: str = field(default_factory=lambda: os.environ.get("VOICE_MODEL", "hi-IN-SwaraNeural"))
    voice_rate: str = field(default_factory=lambda: os.environ.get("VOICE_RATE", "+0%"))
    tts_proxy: str = field(default_factory=lambda: os.environ.get("TTS_PROXY", "").strip())
    # Optional second voice for female speakers, e.g. hi-IN-SwaraNeural
    female_voice: str = field(default_factory=lambda: os.environ.get("FEMALE_VOICE", "").strip())
    tts_concurrency: int = field(default_factory=lambda: _int("TTS_CONCURRENCY", 4))
    segment_gap: float = field(default_factory=lambda: _float("SEGMENT_GAP", 0.35))
    # dialogue mode timing (seconds)
    line_gap: float = field(default_factory=lambda: _float("LINE_GAP", 0.3))
    panel_lead: float = field(default_factory=lambda: _float("PANEL_LEAD", 0.35))
    panel_tail: float = field(default_factory=lambda: _float("PANEL_TAIL", 0.45))
    silent_panel: float = field(default_factory=lambda: _float("SILENT_PANEL_SECONDS", 1.6))

    # Video
    width: int = field(default_factory=lambda: _int("VIDEO_WIDTH", 1920))
    height: int = field(default_factory=lambda: _int("VIDEO_HEIGHT", 1080))
    fps: int = field(default_factory=lambda: _int("VIDEO_FPS", 30))
    crf: int = field(default_factory=lambda: _int("VIDEO_CRF", 22))
    x264_preset: str = field(default_factory=lambda: os.environ.get("X264_PRESET", "veryfast"))
    captions: bool = field(default_factory=lambda: os.environ.get("CAPTIONS", "1") not in ("0", "false", "no"))
    caption_font: str = field(default_factory=lambda: os.environ.get("CAPTION_FONT", "Noto Sans Devanagari"))
    font_dir: str = field(default_factory=lambda: os.environ.get("FONT_DIR", "").strip())

    # Limits
    max_pages: int = field(default_factory=lambda: _int("MAX_PAGES", 120))
    max_panels: int = field(default_factory=lambda: _int("MAX_PANELS", 250))

    # Optional background music: a single audio file or a folder of audio files (picked randomly)
    bgm_path: str = field(default_factory=lambda: os.environ.get("BGM_PATH", "").strip())
    bgm_volume: float = field(default_factory=lambda: _float("BGM_VOLUME", 0.12))
    bgm_fade: float = field(default_factory=lambda: _float("BGM_FADE_SECONDS", 1.5))

    # Optional line spoken at the very end, e.g. "Agla chapter jaldi aayega, subscribe kar lena!"
    outro_text: str = field(default_factory=lambda: os.environ.get("OUTRO_TEXT", "").strip())


def work_root() -> Path:
    root = Path(os.environ.get("WORK_DIR", "")) if os.environ.get("WORK_DIR") else Path(__file__).resolve().parent.parent / "work"
    root.mkdir(parents=True, exist_ok=True)
    return root
