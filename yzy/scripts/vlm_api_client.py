#!/usr/bin/env python3
"""DashScope 兼容 OpenAI 的多模态 API 客户端（仅 yzy L1，不依赖 yx/backend）。"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-vl-max"

SYSTEM_B2 = (
    "你是 VisualFix 方案 B 的分层定位模块。"
    "只根据用户给出的图像与说明作答，严格按用户消息末尾要求的 XML 格式输出，"
    "不要 markdown、不要代码块、不要额外解释。"
)
SYSTEM_B3 = (
    "你是 VisualFix 方案 B 的 CSS 修复模块。"
    "只根据用户给出的图像、CSS 片段与说明作答，严格按用户消息末尾要求的 XML 格式输出，"
    "不要 markdown、不要代码块、不要额外解释。"
)


def load_env_file(path: Path | str | None) -> None:
    if not path:
        return
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _first_env(keys: list[str], default: str | None = None) -> str | None:
    for k in keys:
        v = os.environ.get(k)
        if v and str(v).strip():
            return str(v).strip()
    return default


def ensure_min_image_size(img: Image.Image, min_side: int = 11) -> Image.Image:
    """DashScope VLM 要求宽高均 > 10；过小裁图用白底 pad。"""
    w, h = img.size
    if w >= min_side and h >= min_side:
        return img
    new_w, new_h = max(w, min_side), max(h, min_side)
    out = Image.new("RGB", (new_w, new_h), (255, 255, 255))
    out.paste(img.convert("RGB"), (0, 0))
    return out


def pil_to_data_url(img: Image.Image) -> str:
    img = ensure_min_image_size(img)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def messages_to_api_payload(
    prompt_messages: list[dict[str, Any]],
    *,
    system: str | None = None,
) -> list[dict[str, Any]]:
    """将 row_to_messages 的 user 段转为 OpenAI 多模态 messages。"""
    out: list[dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})
    for msg in prompt_messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            out.append({"role": role, "content": str(content)})
            continue
        blocks: list[dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "image":
                im = block.get("image")
                if isinstance(im, Image.Image):
                    blocks.append(
                        {"type": "image_url", "image_url": {"url": pil_to_data_url(im)}}
                    )
                elif isinstance(im, (bytes, bytearray)):
                    padded = ensure_min_image_size(
                        Image.open(io.BytesIO(bytes(im))).convert("RGB")
                    )
                    buf = io.BytesIO()
                    padded.save(buf, format="PNG")
                    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                    blocks.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        }
                    )
                else:
                    raise TypeError(f"unsupported image type: {type(im)}")
            elif block.get("type") == "text":
                blocks.append({"type": "text", "text": str(block.get("text", ""))})
            else:
                blocks.append(block)
        out.append({"role": role, "content": blocks})
    return out


class VlmApiClient:
    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        temperature: float = 0.0,
        timeout_s: float = 120.0,
        system: str | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.system = system

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        system: str | None = None,
        env_file: str | Path | None = None,
    ) -> "VlmApiClient":
        candidates = [
            env_file,
            os.environ.get("YZY_VLM_API_ENV_FILE"),
            "/root/autodl-tmp/yzy/.env.api",
            "/root/yx/backend/.env",
        ]
        for c in candidates:
            load_env_file(c)
        api_key = _first_env(
            ["YZY_VLM_API_KEY", "VISUALFIX_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY"]
        )
        if not api_key:
            raise RuntimeError(
                "缺少 API Key：设置 YZY_VLM_API_KEY 或 VISUALFIX_API_KEY，或通过 --api-env-file"
            )
        return cls(
            model=model
            or _first_env(["YZY_VLM_API_MODEL", "VISUALFIX_VLM_API_MODEL"], DEFAULT_MODEL)
            or DEFAULT_MODEL,
            api_key=api_key,
            base_url=_first_env(
                ["YZY_VLM_API_BASE_URL", "VISUALFIX_BASE_URL"], DEFAULT_BASE_URL
            )
            or DEFAULT_BASE_URL,
            temperature=float(_first_env(["YZY_VLM_API_TEMPERATURE"], "0") or "0"),
            timeout_s=float(_first_env(["YZY_VLM_API_TIMEOUT"], "120") or "120"),
            system=system,
        )

    def _thinking_disabled(self) -> bool:
        m = self.model.lower()
        return "qwen3.6" in m or "qwen3.5" in m or "qwen3-vl" in m

    def complete(self, prompt_messages: list[dict[str, Any]]) -> str:
        messages = messages_to_api_payload(prompt_messages, system=self.system)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if self._thinking_disabled():
            payload["enable_thinking"] = False
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"VLM API HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"VLM API URLError: {exc.reason}") from exc

        outer = json.loads(raw)
        choices = outer.get("choices") or []
        if not choices:
            raise RuntimeError(f"VLM API empty choices: {raw[:500]}")
        message = choices[0].get("message") or {}
        content = message.get("content", "")
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        return str(content).strip()
