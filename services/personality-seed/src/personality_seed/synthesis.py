"""Planner call: turn a rendered natal chart into personality prose."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import httpx

# Strip Qwen3-style `<think>...</think>` (and the older `<thinking>` form)
# blocks the model emits before its actual answer when thinking mode is on.
# We don't want internal monologue persisted into Naomi's system prompt;
# only the synthesized personality prose.
_THINK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE)


def _strip_think_blocks(text: str) -> str:
    return _THINK_RE.sub("", text).strip()

# Relative to the package root (services/personality-seed/), the synthesis
# system prompt lives at prompts/personality_synthesis.txt.
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_PROMPT_PATH = _PACKAGE_ROOT / "prompts" / "personality_synthesis.txt"

DEFAULT_TEMPERATURE = 0.85
DEFAULT_TOP_P = 0.95
# Qwen3 with thinking mode can burn 500-1500 tokens reasoning before the
# personality starts; the 400-word personality itself is another ~500.
# Bias toward generous: at 8K context with ~1K of input, there's no
# reason to cap output. The model stops on its own when the personality
# is done; max_tokens only matters if it doesn't.
DEFAULT_MAX_TOKENS = 4096
DEFAULT_TIMEOUT_S = 240.0


@dataclass
class SynthesisResult:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int


class SynthesisError(RuntimeError):
    """Raised when the planner call fails or returns an empty response."""


def load_synthesis_prompt(prompt_path: Optional[Path] = None) -> str:
    path = prompt_path or DEFAULT_PROMPT_PATH
    return path.read_text(encoding="utf-8")


def synthesize_personality(
    *,
    chart_text: str,
    planner_url: str,
    planner_model: str,
    bearer: Optional[str] = None,
    prompt_path: Optional[Path] = None,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    client: Optional[httpx.Client] = None,
) -> SynthesisResult:
    """Call an OpenAI-compatible /v1/chat/completions endpoint.

    The request shape mirrors what `inference/src/http.rs::build_chat_body`
    sends from the orchestrator: {model, messages, temperature, top_p,
    max_tokens}. We do NOT send `response_format` here — the synthesis
    prompt asks for plain prose, not structured output.
    """
    system_prompt = load_synthesis_prompt(prompt_path)

    base = planner_url.rstrip("/")
    url = f"{base}/v1/chat/completions"

    headers = {"Content-Type": "application/json"}
    if bearer:
        headers["Authorization"] = f"Bearer {bearer}"

    body = {
        "model": planner_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": chart_text},
        ],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }

    owns_client = client is None
    http = client or httpx.Client(timeout=timeout_s)
    try:
        resp = http.post(url, headers=headers, json=body)
    finally:
        if owns_client:
            http.close()

    if resp.status_code >= 400:
        raise SynthesisError(
            f"planner returned {resp.status_code}: {resp.text[:400]}"
        )

    try:
        data = resp.json()
    except ValueError as e:
        raise SynthesisError(f"planner returned non-JSON body: {e}") from e

    choices = data.get("choices") or []
    if not choices:
        raise SynthesisError("planner response had no choices")
    text = (choices[0].get("message") or {}).get("content") or ""
    text = _strip_think_blocks(text)
    if not text:
        raise SynthesisError(
            "planner returned empty content (after stripping any <think> blocks)"
        )

    usage = data.get("usage") or {}
    return SynthesisResult(
        text=text,
        model=data.get("model", planner_model),
        prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
        completion_tokens=int(usage.get("completion_tokens", 0) or 0),
    )
