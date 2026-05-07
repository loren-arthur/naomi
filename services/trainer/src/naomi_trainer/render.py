"""Python port of `agent/src/render.rs`.

The amygdala trunk consumes a stream of rendered events at wake time.
At sleep time the trainer rebuilds the same stream from trace JSONL so
training windows match wake-time inputs byte-for-byte.

This module mirrors `agent/src/render.rs`. Drift is a correctness bug —
divergent rendering would produce different trunk hidden states at train
time vs. wake time. Keep the two in sync; if you change one, change both.

Returns `None` for events the wake-time amygdala does not consume
(its own readouts, structural markers, accounting events).
"""

from __future__ import annotations

import json
from typing import Any, Optional, Tuple

# Event types the amygdala consumes, mapped to the `kind` marker the
# service uses when prepending the special token.
_RENDERABLE_TYPES = {
    "Observation": "obs",
    "HippoRetrieval": "retrieval",
    "PlannerProposal": "plan",
    "PlanCommit": "commit",
    "ExecutorCall": "exec",
    "ExecutorResult": "result",
    "Interrupt": "interrupt",
    "Override": "override",
}
# Anything not in `_RENDERABLE_TYPES` returns `None` from
# `render_for_amygdala`. That includes `TrunkSwap`, `TrainingRun`,
# `AmygdalaReadout`, and the rest of the structural / accounting events
# the wake-time amygdala does not consume.


def render_for_amygdala(event: dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Return `(kind, text)` for events the amygdala consumes; `None` otherwise.

    Mirrors `agent/src/render.rs::render_for_amygdala`.
    """
    ty = event.get("type", "")
    kind = _RENDERABLE_TYPES.get(ty)
    if kind is None:
        return None
    data = event.get("data") or {}
    if ty == "Observation":
        return kind, _render_observation(data)
    if ty == "HippoRetrieval":
        return kind, _render_retrieval(data)
    if ty == "PlannerProposal":
        return kind, _render_proposal(data)
    if ty == "PlanCommit":
        return kind, _render_commit(data)
    if ty == "ExecutorCall":
        return kind, _render_exec_call(data)
    if ty == "ExecutorResult":
        return kind, _render_exec_result(data)
    if ty == "Interrupt":
        return kind, _render_interrupt(data)
    if ty == "Override":
        return kind, _render_override(data)
    return None


def _render_observation(data: dict[str, Any]) -> str:
    channel = data.get("channel", "")
    raw = data.get("raw") or {}
    s = f"channel: {channel}\n"
    text = raw.get("text") if isinstance(raw, dict) else None
    if isinstance(text, str):
        s += f"text: {text}\n"
    else:
        s += f"raw: {json.dumps(raw)}\n"
    return s


def _render_retrieval(data: dict[str, Any]) -> str:
    s = f"query: {data.get('query', '')}\n"
    ids = data.get("episode_ids") or []
    scores = data.get("scores") or []
    for ep_id, score in zip(ids, scores):
        s += f"hit {ep_id} score={float(score):.4f}\n"
    return s


def _render_proposal(data: dict[str, Any]) -> str:
    iteration = data.get("iteration_n", 0)
    s = f"iteration: {iteration}\n"
    s += "thinking:\n"
    s += str(data.get("reasoning_text", ""))
    s += "\n"
    for i, plan in enumerate(data.get("candidates") or []):
        s += f"candidate {i}:\n"
        for j, step in enumerate(plan.get("steps") or []):
            action = step.get("action") or {}
            tool = action.get("tool_name", "")
            args = action.get("args")
            reason = step.get("reason", "")
            s += f"  step {j}: {tool}({_render_value(args)}) because: {reason}\n"
    return s


def _render_commit(data: dict[str, Any]) -> str:
    plan = data.get("plan") or {}
    s = ""
    for i, step in enumerate(plan.get("steps") or []):
        action = step.get("action") or {}
        tool = action.get("tool_name", "")
        args = action.get("args")
        reason = step.get("reason", "")
        s += f"step {i}: {tool}({_render_value(args)}) because: {reason}\n"
    return s


def _render_exec_call(data: dict[str, Any]) -> str:
    tool = data.get("tool", "")
    args = data.get("args")
    return f"tool: {tool}\nargs: {_render_value(args)}\n"


def _render_exec_result(data: dict[str, Any]) -> str:
    tool = data.get("tool", "")
    output = data.get("output")
    s = f"tool: {tool}\noutput: {_render_value(output)}\n"
    err = data.get("error")
    if isinstance(err, dict):
        s += f"error: {err.get('kind', '')} - {err.get('message', '')}\n"
    s += f"latency_ms: {int(data.get('latency_ms', 0))}\n"
    return s


def _render_interrupt(data: dict[str, Any]) -> str:
    return (
        f"candidate_idx: {data.get('candidate_idx', 0)}\n"
        f"strength: {data.get('strength', 0)}\n"
    )


def _render_override(data: dict[str, Any]) -> str:
    return (
        f"candidate_idx: {data.get('candidate_idx', 0)}\n"
        f"justification: {data.get('justification', '')}\n"
    )


def _render_value(v: Any) -> str:
    """Match Rust's `Display` for `serde_json::Value`: compact JSON."""
    if v is None:
        return "null"
    return json.dumps(v, separators=(",", ":"))
