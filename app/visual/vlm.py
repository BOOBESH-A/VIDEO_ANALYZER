"""Qwen3-VL local captioner & multi-frame visual QA for 16 GB Colab T4.

- Default: Qwen/Qwen3-VL-4B-Instruct in float16 with SDPA (no bf16, no FlashAttention2)
- Optional: Qwen/Qwen3-VL-8B-Instruct in 4-bit via bitsandbytes
- Includes startup load verification and explicit GPU memory unloading.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.config import Settings
from app.gpu import has_cuda, release_gpu_memory

FACTUAL_CAPTION_PROMPT = (
    "Describe what is visibly shown in this video frame in 1-2 short factual sentences: "
    "subjects, actions, diagrams, or readable UI elements. "
    "Describe ONLY what is directly visible; do not speculate."
)

LoaderFn = Callable[[str, bool], Tuple[Any, Any]]


def _default_qwen3vl_loader(model_name: str, load_in_4bit: bool) -> Tuple[Any, Any]:
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    cuda_ok = has_cuda()
    kwargs: Dict[str, Any] = {
        "attn_implementation": "sdpa",  # T4 does not support FlashAttention2
        "low_cpu_mem_usage": True,
    }
    if cuda_ok:
        kwargs["torch_dtype"] = torch.float16  # T4 requires fp16 (no bf16)
        kwargs["device_map"] = "auto"
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
    else:
        kwargs["torch_dtype"] = torch.float32

    processor = AutoProcessor.from_pretrained(model_name)
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_name, **kwargs)
    model.eval()
    return processor, model


def _load_rgb_resized(path: Path, max_dim: int = 768):
    from PIL import Image

    with Image.open(path) as raw:
        img = raw.convert("RGB")
        if max(img.size) > max_dim:
            img.thumbnail((max_dim, max_dim))
        return img.copy()


class Qwen3VLCaptioner:
    """Wrapper for Qwen3-VL-4B-Instruct (fp16) or Qwen3-VL-8B (4-bit) with safe T4 memory handling."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        load_in_4bit: Optional[bool] = None,
        loader: LoaderFn = _default_qwen3vl_loader,
    ) -> None:
        cfg = Settings()
        self.model_name = (model_name or cfg.vlm_model_name).strip()
        auto_4bit = "8b" in self.model_name.lower()
        self.load_in_4bit = load_in_4bit if load_in_4bit is not None else (cfg.vlm_load_in_4bit or auto_4bit)
        self._loader = loader
        self._processor: Any = None
        self._model: Any = None

    def startup_check(self) -> None:
        """Verify at startup that the configured Qwen3-VL model and processor load cleanly."""
        if self._model is not None and self._processor is not None:
            return
        try:
            self._processor, self._model = self._loader(self.model_name, self.load_in_4bit)
        except Exception as exc:
            self.unload()
            raise RuntimeError(
                f"Failed to load VLM '{self.model_name}' (4bit={self.load_in_4bit}): {exc}"
            ) from exc

    def _generate_from_images(
        self,
        image_paths: List[Path],
        prompt: str,
        max_dim: int,
        max_new_tokens: int,
        extra_images: Optional[List[Any]] = None,
    ) -> str:
        self.startup_check()
        import torch

        images = [_load_rgb_resized(p, max_dim=max_dim) for p in image_paths]
        if extra_images:
            images.extend(extra_images)
        content: List[Dict[str, Any]] = [{"type": "image", "image": img} for img in images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]

        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        device = getattr(self._model, "device", "cuda" if has_cuda() else "cpu")
        if hasattr(inputs, "to"):
            inputs = inputs.to(device)

        with torch.no_grad():
            out_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        prompt_len = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else 0
        gen_tokens = out_ids[:, prompt_len:]
        decoded = self._processor.batch_decode(gen_tokens, skip_special_tokens=True)
        return (decoded[0] if decoded else "").strip()

    def caption_frame(self, image_path: Path, prompt: str = FACTUAL_CAPTION_PROMPT) -> str:
        """Generate a short factual caption for one sparse video frame."""
        return self._generate_from_images([image_path], prompt, max_dim=768, max_new_tokens=64)

    def answer_frames(
        self,
        image_paths: List[Path],
        question: str,
        max_new_tokens: int = 180,
        include_zoom_crops: bool = False,
    ) -> str:
        """Inspect multiple frames (up to 1024px long side + optional zoom crops for tiny text)."""
        if not image_paths:
            return ""
        extra_crops = []
        if include_zoom_crops:
            try:
                from PIL import Image

                mid_path = image_paths[len(image_paths) // 2]
                with Image.open(mid_path) as raw:
                    rgb = raw.convert("RGB")
                    w, h = rgb.size
                    # Central zoom crop + top/bottom high-detail crops for small UI text
                    cw, ch = max(1, w // 2), max(1, h // 2)
                    extra_crops.append(rgb.crop((w // 4, h // 4, w // 4 + cw, h // 4 + ch)).copy())
            except Exception:
                extra_crops = []
        prompt = (
            f"Question: {question}\n"
            "Answer concisely using ONLY what is visibly shown across these video frames. "
            "If the answer is not visible, say 'Not visible in these frames.'"
        )
        return self._generate_from_images(
            image_paths,
            prompt,
            max_dim=1024,
            max_new_tokens=max_new_tokens,
            extra_images=extra_crops,
        )

    def unload(self) -> None:
        """Free Qwen3-VL model and processor from RAM/VRAM."""
        m, p = self._model, self._processor
        self._model = None
        self._processor = None
        release_gpu_memory(m, p)
