"""OpenAI-compatible LLM/VLM wrapper with disk caching, TPM budgeting, retries, and Pydantic validation."""
from __future__ import annotations

import base64
from collections import deque
import hashlib
import io
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Protocol, Tuple, Type, TypeVar

from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError
from pydantic import BaseModel, ValidationError

from app.config import Settings

T = TypeVar("T", bound=BaseModel)

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_RETRY_IN_RE = re.compile(r"try again in\s*([0-9]+(?:\.[0-9]+)?)\s*(ms|s)?", re.IGNORECASE)


class LLMConfigError(RuntimeError):
    """Raised when required LLM configuration (e.g. API key or model) is missing or invalid."""


class LLMResponseError(RuntimeError):
    """Raised when an LLM fails to return valid structured output after retries."""


class ChatCompletionsProtocol(Protocol):
    """Minimal structural protocol matching OpenAI's client.chat.completions."""

    def create(self, **kwargs: Any) -> Any: ...


def extract_json_payload(raw_text: str) -> Any:
    """Extract and parse a JSON object or array from raw LLM text output."""
    text = _THINK_RE.sub("", raw_text).strip()
    fence_match = _FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    first_obj = text.find("{")
    first_arr = text.find("[")
    starts = [i for i in (first_obj, first_arr) if i != -1]
    if not starts:
        raise ValueError("No JSON object or array found in response")
    start = min(starts)
    open_ch = text[start]
    close_ch = "}" if open_ch == "{" else "]"
    end = text.rfind(close_ch)
    if end <= start:
        raise ValueError("Unclosed JSON payload in response")
    return json.loads(text[start : end + 1])


def _mime_for_path(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".png":
        return "image/png"
    if ext == ".webp":
        return "image/webp"
    return "image/jpeg"


def _encode_frame_bytes(path: Path, max_dim: int = 768) -> tuple[bytes, str]:
    """Read an image file, downscaling large frames to reduce VLM token usage."""
    raw = path.read_bytes()
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as img:
            w, h = img.size
            if max(w, h) > max_dim:
                img = img.convert("RGB")
                img.thumbnail((max_dim, max_dim))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=80)
                return buf.getvalue(), "image/jpeg"
    except Exception:
        pass
    return raw, _mime_for_path(path)


def _retry_delay_seconds(exc: Exception, attempt: int) -> float:
    """Compute wait duration from error message/headers or exponential backoff."""
    resp = getattr(exc, "response", None)
    if resp is not None:
        hdr = resp.headers.get("retry-after")
        if hdr:
            try:
                return min(65.0, max(0.5, float(hdr) + 0.5))
            except ValueError:
                pass
    m = _RETRY_IN_RE.search(str(exc))
    if m:
        val = float(m.group(1))
        unit = (m.group(2) or "s").lower()
        secs = val / 1000.0 if unit == "ms" else val
        return min(65.0, max(0.5, secs + 0.5))
    return min(60.0, float(2 ** attempt) * 2.0)


def _estimate_tokens(messages: List[Dict[str, Any]], max_tokens: int = 400) -> int:
    chars = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    chars += len(str(part.get("text", "")))
                else:
                    chars += 800  # rough image token placeholder
    return max(1, (chars // 4) + max_tokens)


class _TPMBudget:
    """Sliding 60-second tokens-per-minute throttle."""

    def __init__(
        self,
        tpm_limit: int,
        time_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.tpm_limit = tpm_limit
        self._now = time_fn
        self._sleep = sleep_fn
        self._events: Deque[Tuple[float, int]] = deque()
        self._lock = threading.Lock()

    def wait_for_budget(self, est_tokens: int) -> None:
        if self.tpm_limit <= 0 or est_tokens <= 0:
            return
        while True:
            wait_s = 0.0
            with self._lock:
                now = self._now()
                while self._events and now - self._events[0][0] >= 60.0:
                    self._events.popleft()
                used = sum(tok for _, tok in self._events)
                if used == 0 or used + est_tokens <= self.tpm_limit:
                    self._events.append((now, est_tokens))
                    return
                oldest_ts = self._events[0][0]
                wait_s = max(0.1, 60.1 - (now - oldest_ts))
            self._sleep(wait_s)


def _is_413_error(exc: Exception) -> bool:
    code = getattr(exc, "status_code", None)
    if code == 413:
        return True
    msg = str(exc).lower()
    return "413" in msg or "request too large" in msg


def _shrink_last_user_message(messages: List[Dict[str, Any]], factor: float = 0.72) -> List[Dict[str, Any]]:
    """Shrink oversized user text message before retrying a 413 Request Too Large error."""
    out = [dict(m) for m in messages]
    for idx in range(len(out) - 1, -1, -1):
        content = out[idx].get("content")
        if out[idx].get("role") == "user" and isinstance(content, str) and len(content) > 600:
            keep = max(400, int(len(content) * factor))
            out[idx]["content"] = content[:keep] + "\n...[truncated for token limit]"
            break
    return out


class LLMClient:
    """Thin wrapper over any OpenAI-compatible endpoint with caching, TPM budget, and per-task models."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        vlm_model: Optional[str] = None,
        timeout_s: Optional[float] = None,
        max_retries: Optional[int] = None,
        rate_limit_retries: int = 4,
        tpm_budget: Optional[int] = None,
        cache_dir: Optional[str | Path] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        time_fn: Callable[[], float] = time.monotonic,
        client: Optional[OpenAI] = None,
        cfg: Optional[Settings] = None,
    ) -> None:
        resolved_cfg = cfg if cfg is not None else Settings()
        self.base_url = (base_url if base_url is not None else resolved_cfg.llm_base_url).strip()
        self.api_key = (api_key if api_key is not None else resolved_cfg.llm_api_key).strip()
        self.model = (model if model is not None else resolved_cfg.llm_model).strip()
        resolved_vlm = vlm_model if vlm_model is not None else resolved_cfg.vlm_model
        self.vlm_model = resolved_vlm.strip() or self.model
        self.role_models: Dict[str, str] = {
            "bulk": resolved_cfg.llm_model_bulk.strip(),
            "judge": resolved_cfg.llm_model_judge.strip(),
            "write": resolved_cfg.llm_model_write.strip(),
            "chat": resolved_cfg.llm_model_chat.strip(),
        }
        self.timeout_s = timeout_s if timeout_s is not None else resolved_cfg.llm_timeout_s
        self.max_retries = max_retries if max_retries is not None else resolved_cfg.llm_max_retries
        self.rate_limit_retries = rate_limit_retries
        self._sleep = sleep_fn
        self._client = client
        budget = tpm_budget if tpm_budget is not None else resolved_cfg.llm_tpm_budget
        self._tpm = _TPMBudget(budget, time_fn=time_fn, sleep_fn=sleep_fn)

        if cache_dir is not None:
            self.cache_dir: Optional[Path] = Path(cache_dir)
        elif client is None:
            raw_cache = resolved_cfg.llm_cache_dir.strip() or str(Path(resolved_cfg.data_dir) / "llm_cache")
            self.cache_dir = Path(raw_cache)
        else:
            # Keep injected mock-client unit tests isolated from disk cache unless cache_dir is passed.
            self.cache_dir = None

        self.call_counts: Dict[str, int] = {}
        self.cache_hits: int = 0

    def model_for_role(self, role: str) -> str:
        """Resolve per-task model override (`bulk`, `judge`, `write`, `chat`) or default `self.model`."""
        r = role.lower().strip()
        if r in ("bulk", "context_bulk"):
            return self.role_models["bulk"] or self.model
        if r in ("judge", "relation_judge", "sequence_tiebreak", "verify_judge"):
            return self.role_models["judge"] or self.model
        if r in ("write", "explain_write"):
            return self.role_models["write"] or self.model
        if r in ("chat", "chat_rewrite"):
            return self.role_models["chat"] or self.model
        return self.model

    def _record_call(self, role: str) -> None:
        self.call_counts[role] = self.call_counts.get(role, 0) + 1

    def total_calls(self) -> int:
        return sum(self.call_counts.values())

    def _cache_path(self, model_name: str, messages: List[Dict[str, Any]], extra_key: str = "") -> Optional[Path]:
        if self.cache_dir is None:
            return None
        payload = json.dumps(
            {"model": model_name, "messages": messages, "extra": extra_key},
            sort_keys=True,
            ensure_ascii=False,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _read_cache(self, path: Optional[Path]) -> Optional[str]:
        if path is None or not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            self.cache_hits += 1
            return str(data["content"])
        except Exception:
            return None

    def _write_cache(self, path: Optional[Path], model_name: str, role: str, content: str) -> None:
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"model": model_name, "role": role, "content": content}, f, ensure_ascii=False)
        os.replace(tmp, path)

    def _chat_create(self, **kwargs: Any) -> Any:
        """Call chat.completions.create with TPM budgeting and retry/wait on 429, 413, and timeouts."""
        client = self._get_client()
        cur_kwargs = dict(kwargs)
        for attempt in range(self.rate_limit_retries + 1):
            est = _estimate_tokens(cur_kwargs.get("messages", []), int(cur_kwargs.get("max_tokens", 400)))
            self._tpm.wait_for_budget(est)
            try:
                return client.chat.completions.create(**cur_kwargs)
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                if attempt >= self.rate_limit_retries:
                    raise
                self._sleep(_retry_delay_seconds(exc, attempt))
            except Exception as exc:
                code = getattr(exc, "status_code", None)
                if (code == 429 or _is_413_error(exc)) and attempt < self.rate_limit_retries:
                    self._sleep(_retry_delay_seconds(exc, attempt))
                    if _is_413_error(exc):
                        cur_kwargs["messages"] = _shrink_last_user_message(cur_kwargs.get("messages", []))
                    continue
                raise

    def verify_models(self, check_vlm: Optional[bool] = None) -> None:
        """Fail fast at startup if API key, base URL, or any configured per-task model is invalid."""
        self._get_client()
        use_vlm = check_vlm if check_vlm is not None else Settings().use_vlm_captioner
        ordered_models: List[str] = []
        candidates = [
            self.model,
            self.role_models["bulk"],
            self.role_models["judge"],
            self.role_models["write"],
            self.role_models["chat"],
        ]
        if use_vlm:
            candidates.append(self.vlm_model)

        for m in candidates:
            if m and m not in ordered_models:
                ordered_models.append(m)

        for m in ordered_models:
            try:
                self._chat_create(
                    model=m,
                    messages=[{"role": "user", "content": "ok"}],
                    max_tokens=1,
                    temperature=0.0,
                )
            except Exception as exc:
                raise LLMConfigError(
                    f"Model check failed for '{m}' at '{self.base_url}': {exc}"
                ) from exc

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise LLMConfigError(
                "LLM_API_KEY is not set. Configure LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL."
            )
        self._client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout_s,
        )
        return self._client

    def complete_text(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        role: str = "text",
        use_cache: bool = True,
    ) -> str:
        """Send a text prompt using the role's configured model, with disk caching."""
        target_model = self.model_for_role(role)
        messages: List[Dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        cpath = self._cache_path(target_model, messages) if use_cache else None
        cached = self._read_cache(cpath)
        if cached is not None:
            return cached.strip()

        self._record_call(role)
        resp = self._chat_create(
            model=target_model,
            messages=messages,
            temperature=temperature,
        )
        content = (resp.choices[0].message.content or "").strip()
        self._write_cache(cpath, target_model, role, content)
        return content

    def complete_json(
        self,
        prompt: str,
        schema: Type[T],
        system_prompt: str = "",
        temperature: float = 0.0,
        role: str = "json",
        use_cache: bool = True,
    ) -> T:
        """Request JSON conforming to `schema`, validate with Pydantic, and cache valid JSON on disk."""
        target_model = self.model_for_role(role)
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        sys_parts = [p for p in [system_prompt.strip()] if p]
        sys_parts.append(
            "Respond ONLY with valid JSON matching this JSON Schema (no markdown or extra prose):\n"
            f"{schema_json}"
        )
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": "\n\n".join(sys_parts)},
            {"role": "user", "content": prompt},
        ]

        cpath = self._cache_path(target_model, messages, extra_key=schema.__name__) if use_cache else None
        cached = self._read_cache(cpath)
        if cached is not None:
            try:
                return schema.model_validate(extract_json_payload(cached))
            except (ValueError, ValidationError):
                pass  # Fall through to live regeneration if cache is corrupt.

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            self._record_call(role)
            resp = self._chat_create(
                model=target_model,
                messages=messages,
                temperature=temperature,
            )
            raw = resp.choices[0].message.content or ""
            try:
                parsed = extract_json_payload(raw)
                validated = schema.model_validate(parsed)
                self._write_cache(cpath, target_model, role, validated.model_dump_json())
                return validated
            except (ValueError, ValidationError) as exc:
                last_err = exc
                if attempt >= self.max_retries:
                    break
                messages.append({"role": "assistant", "content": raw})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous output failed JSON/schema validation: {exc}. "
                            "Return ONLY corrected valid JSON matching the schema."
                        ),
                    }
                )
        raise LLMResponseError(
            f"Failed to obtain valid {schema.__name__} after {self.max_retries + 1} attempts: {last_err}"
        )

    def caption_image(
        self,
        image_path: str | Path,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 160,
        role: str = "optional_vision",
    ) -> str:
        """Send a local image frame to the configured VLM and return its text description."""
        path = Path(image_path)
        raw_bytes, mime = _encode_frame_bytes(path)
        b64 = base64.b64encode(raw_bytes).decode("ascii")

        messages: List[Dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64}"},
                    },
                ],
            }
        )

        self._record_call(role)
        resp = self._chat_create(
            model=self.vlm_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = resp.choices[0].message.content
        return (content or "").strip()
