#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tiny Ollama client for Qwen2.5-VL 7B (vision) with custom system + user prompts.
- Text-only or image+text
- Non-streaming (returns full text) or streaming (yields chunks)
"""

from __future__ import annotations
import base64
import json
import os
from pathlib import Path
from typing import Iterable, List, Optional, Dict, Any

import requests

# Default model + host/port. Override via args to call_chat() / env var OLLAMA_HOST.
DEFAULT_MODEL = "qwen2.5vl:7b"
DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:6666")

def _b64_image(path: str | Path) -> str:
    p = Path(path)
    with p.open("rb") as f:
        return base64.b64encode(f.read()).decode("ascii")

def _make_messages(system_prompt: str, user_prompt: str, image_paths: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    msgs: List[Dict[str, Any]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    user: Dict[str, Any] = {"role": "user", "content": user_prompt}
    if image_paths:
        user["images"] = [_b64_image(p) for p in image_paths]
    msgs.append(user)
    return msgs

def call_chat(
    system_prompt: str,
    user_prompt: str,
    image_paths: Optional[List[str]] = None,
    *,
    model: str = DEFAULT_MODEL,
    host: str = DEFAULT_HOST,
    stream: bool = False,
    temperature: float = 0.2,
    num_ctx: int = 8192,
    extra_options: Optional[Dict[str, Any]] = None,
    timeout: int = 300,
) -> str | Iterable[str]:
    """
    Call Ollama /api/chat with Qwen2.5-VL.

    Returns:
      - str if stream=False (single concatenated response)
      - generator[str] if stream=True (yield chunks)

    Args:
      system_prompt: content for the 'system' role.
      user_prompt: content for the 'user' role.
      image_paths: optional list of image file paths.
      model: model name (default "qwen2.5vl:7b").
      host: base URL for Ollama (default from OLLAMA_HOST or http://127.0.0.1:11434).
      stream: True to yield tokens as they arrive.
      temperature, num_ctx: passed to Ollama 'options'.
      extra_options: dict merged into 'options' (e.g., {"top_p": 0.9}).
      timeout: requests timeout (seconds).
    """
    # --- normalize host ---
    # If user sets OLLAMA_HOST="127.0.0.1:6666", add scheme.
    if not host.startswith("http://") and not host.startswith("https://"):
        host = "http://" + host

    host = host.rstrip("/")

    # If someone accidentally passed "/api/chat" in host, strip it
    if host.endswith("/api/chat"):
        host = host[: -len("/api/chat")]

    url = f"{host}/api/chat"
    # -----------------------
    options = {"temperature": temperature, "num_ctx": num_ctx}
    if extra_options:
        options.update(extra_options)

    payload = {
        "model": model,
        "messages": _make_messages(system_prompt, user_prompt, image_paths),
        "stream": stream,
        "options": options,
    }

    if stream:
        # Stream server-sent events, parse incrementally.
        resp = requests.post(url, json=payload, stream=True, timeout=timeout)
        resp.raise_for_status()

        def gen():
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                # Each line is a JSON object
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # Typical shape: {"message":{"role":"assistant","content":"..."}, "done":false}
                if "message" in obj and "content" in obj["message"]:
                    yield obj["message"]["content"]
                if obj.get("done"):
                    break
        return gen()

    # Non-streaming: single JSON with full message
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    # data["message"]["content"] contains the assistant text
    return data.get("message", {}).get("content", "")

# ---- Convenience wrappers -----------------------------------------------

def summarize_image(system_prompt: str, user_prompt: str, image_path: str, **kwargs) -> str:
    """Simple helper for one image."""
    return call_chat(system_prompt, user_prompt, [image_path], **kwargs)  # type: ignore[return-value]

def chat_text_only(system_prompt: str, user_prompt: str, **kwargs) -> str:
    """Text-only usage; still uses the vision model."""
    return call_chat(system_prompt, user_prompt, None, **kwargs)  # type: ignore[return-value]

# ---- CLI demo ------------------------------------------------------------

if __name__ == "__main__":
    # Quick demo: edit these or pass via your own script
    sys_prompt = "You are a precise plot reader."
    usr_prompt = "Describe the key elements in this image."
    demo_image = None  # e.g., "/workspace/sample.jpg"

    if demo_image and Path(demo_image).exists():
        print(summarize_image(sys_prompt, usr_prompt, demo_image))
    else:
        print(chat_text_only(sys_prompt, "Say hello and list three capabilities."))
