"""Environment-driven application configuration."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def resolve_media_binary(name: str) -> str:
    """Locate ffmpeg/ffprobe on PATH, or fall back to standard Windows WinGet/FFmpeg locations."""
    found = shutil.which(name)
    if found:
        return found

    if os.name == "nt":
        exe = f"{name}.exe"
        candidates: list[Path] = []
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            winget_root = Path(local_app) / "Microsoft" / "WinGet"
            candidates.append(winget_root / "Links" / exe)
            pkg_root = winget_root / "Packages"
            if pkg_root.exists():
                candidates.extend(sorted(pkg_root.glob(f"*FFmpeg*/**/bin/{exe}")))
        candidates.append(Path("C:/ffmpeg/bin") / exe)
        for cand in candidates:
            if cand.is_file():
                return str(cand)

    return name


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: str = Field(default="./data")

    # OpenAI-compatible LLM settings (plus optional per-task model overrides)
    llm_base_url: str = Field(default="https://api.openai.com/v1")
    llm_api_key: str = Field(default="")
    llm_model: str = Field(default="gpt-4o-mini")
    llm_model_bulk: str = Field(default="")
    llm_model_judge: str = Field(default="")
    llm_model_write: str = Field(default="")
    llm_model_chat: str = Field(default="")
    vlm_model: str = Field(default="")
    llm_timeout_s: float = Field(default=60.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)
    llm_tpm_budget: int = Field(default=7000, ge=0)
    llm_cache_dir: str = Field(default="")

    # Speech-to-text (T4 default: large-v3 cuda float16 -> medium -> CPU base int8)
    whisper_model: str = Field(default="large-v3")
    whisper_fallback_model: str = Field(default="medium")
    whisper_cpu_model: str = Field(default="base")
    whisper_device: str = Field(default="auto")
    whisper_compute_type: str = Field(default="auto")
    audio_window_min_s: float = Field(default=30.0, gt=0)
    audio_window_max_s: float = Field(default=60.0, gt=0)

    # Three-layer visual settings
    scene_threshold: float = Field(default=0.30, gt=0, lt=1)
    fallback_frame_interval_s: float = Field(default=15.0, gt=0)
    max_frames_per_video: int = Field(
        default=150,
        ge=1,
        validation_alias=AliasChoices("MAX_FRAMES", "MAX_FRAMES_PER_VIDEO"),
    )
    frame_dedup_threshold: float = Field(default=0.96, ge=0, le=1)
    clip_model_name: str = Field(default="openai/clip-vit-base-patch32")
    clip_fps: float = Field(default=1.0, gt=0)

    # Local Vision-Language Model (fp16 SDPA on T4, optional 4-bit for 8B)
    vlm_model_name: str = Field(default="Qwen/Qwen3-VL-4B-Instruct")
    vlm_load_in_4bit: bool = Field(default=False)
    use_vlm_captioner: bool = Field(default=False)
    vlm_max_key_frames: int = Field(default=3, ge=0)
    local_caption_model: str = Field(default="Qwen/Qwen3-VL-4B-Instruct")

    # Embeddings, local NLI & thresholds
    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    local_nli_model: str = Field(default="cross-encoder/nli-deberta-v3-small")
    nli_high_confidence: float = Field(default=0.75, ge=0, le=1)
    nli_low_confidence: float = Field(default=0.45, ge=0, le=1)
    relation_uncertain_threshold: float = Field(default=0.55, ge=0, le=1)
    duplicate_similarity_threshold: float = Field(default=0.92, ge=0, le=1)
    group_distance_threshold: float = Field(default=0.45, ge=0, le=2)
    sequence_uncertain_threshold: float = Field(default=0.60, ge=0, le=1)


settings = Settings()
