"""Read trace JSONL, build training datasets.

Two outputs:

* `DpoSample` — one per `PlannerPreference` event, hydrated with the
  prompt the wake-time planner saw and the chosen/rejected `Plan`
  payloads (rendered the same way the wake parser emitted them).
* `AmygdalaSample` — one per `OutcomeLabel` event whose subject is an
  `AmygdalaReadout`. Carries the input/candidate flag, the wake-time
  signal, and the hindsight label.

Datasets are JSONL on disk so the heavy training step (Unsloth) reads
them without re-walking the trace.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator


# ---------------------------------------------------------------------------
# Trace iteration
# ---------------------------------------------------------------------------


def iter_events(trace_dir: Path) -> Iterator[dict[str, Any]]:
    """Yield every event across `trace_dir/events/*.jsonl` in filename order.

    Filenames are `YYYY-MM-DD.jsonl`, which sort chronologically.
    """
    events_dir = trace_dir / "events"
    if not events_dir.exists():
        return
    for path in sorted(events_dir.glob("*.jsonl")):
        with path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    # Match the Rust loader's strictness later if needed;
                    # at training time, skipping a corrupt line is fine.
                    continue


# ---------------------------------------------------------------------------
# DPO
# ---------------------------------------------------------------------------


@dataclass
class DpoSample:
    """One preference pair.

    The TRL DPOTrainer wants `(prompt, chosen, rejected)` strings. We
    render the wake-time planner's prompt as `prompt`, and the two
    `Plan` objects (committed vs. preferred) as `chosen` / `rejected`
    text in the same `<plan>...</plan>` shape the parser consumes.
    """

    prompt: str
    chosen: str
    rejected: str
    rationale: str = ""

    def to_jsonl(self) -> str:
        return json.dumps(
            {
                "prompt": self.prompt,
                "chosen": self.chosen,
                "rejected": self.rejected,
                "rationale": self.rationale,
            }
        )


def _render_plan(plan: dict[str, Any]) -> str:
    """Render a Plan dict as the `<plan goal=...>` block the parser emits."""
    goal = plan.get("goal", "")
    steps = plan.get("steps", []) or []
    out = [f'<plan goal="{_xml_escape(goal)}">']
    for step in steps:
        action = step.get("action") or {}
        tool = action.get("tool_name", "")
        args = action.get("args") or {}
        reason = step.get("reason", "")
        out.append(f'  <step reason="{_xml_escape(reason)}">')
        # Emit `<tool>...args...</tool>` matching what the wake parser
        # accepts. For free-form args, JSON-stringify.
        if "text" in args and isinstance(args["text"], str):
            out.append(f"    <{tool}>{_xml_escape(args['text'])}</{tool}>")
        elif args:
            out.append(f"    <{tool}>{json.dumps(args)}</{tool}>")
        else:
            out.append(f"    <{tool}></{tool}>")
        out.append("  </step>")
    out.append("</plan>")
    return "\n".join(out)


def _xml_escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _build_event_index(events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {e["event_id"]: e for e in events}


def _find_prompt_text(
    events: list[dict[str, Any]], cycle_id: str
) -> str:
    """Reconstruct the planner prompt for `cycle_id`.

    Without the rendered prompt persisted in the trace, we approximate
    from the cycle's Observation: the prompt for DPO is the question
    the planner had to answer. A future iteration may persist the full
    rendered prompt as a side-event.
    """
    for ev in events:
        if ev.get("cycle_id") == cycle_id and ev.get("type") == "Observation":
            data = ev.get("data") or {}
            channel = data.get("channel", "")
            raw = data.get("raw") or {}
            # Surface the most planner-actionable form: chat text if
            # present, channel + raw otherwise.
            if isinstance(raw, dict) and "text" in raw:
                return f"channel={channel}\nuser: {raw['text']}"
            return f"channel={channel}\nraw={json.dumps(raw)}"
    return ""


def build_dpo_dataset(trace_dir: Path) -> list[DpoSample]:
    """Walk the trace and emit one `DpoSample` per `PlannerPreference`.

    Skips preferences that reference event_ids we can't resolve (the
    Rust reflection module already drops unknown ids before writing,
    so this is belt-and-suspenders).
    """
    events = list(iter_events(trace_dir))
    by_id = _build_event_index(events)

    samples: list[DpoSample] = []
    for ev in events:
        if ev.get("type") != "PlannerPreference":
            continue
        data = ev.get("data") or {}
        chosen_ev = by_id.get(data.get("chosen_event_id", ""))
        rejected_ev = by_id.get(data.get("rejected_event_id", ""))
        if not chosen_ev or not rejected_ev:
            continue

        chosen_plan = _plan_from_event(chosen_ev)
        rejected_plan = _plan_from_event(rejected_ev)
        if chosen_plan is None or rejected_plan is None:
            continue

        prompt = _find_prompt_text(events, chosen_ev.get("cycle_id", ""))
        samples.append(
            DpoSample(
                prompt=prompt,
                chosen=_render_plan(chosen_plan),
                rejected=_render_plan(rejected_plan),
                rationale=data.get("rationale", ""),
            )
        )
    return samples


def _plan_from_event(ev: dict[str, Any]) -> dict[str, Any] | None:
    """Pull the Plan dict out of a `PlanCommit` or `PlannerProposal`."""
    data = ev.get("data") or {}
    if ev.get("type") == "PlanCommit":
        return data.get("plan")
    if ev.get("type") == "PlannerProposal":
        candidates = data.get("candidates") or []
        if candidates:
            return candidates[0]
    return None


# ---------------------------------------------------------------------------
# Amygdala
# ---------------------------------------------------------------------------


@dataclass
class AmygdalaSample:
    """One supervised example for the amygdala heads.

    `state_hash` lets the trainer skip re-running the trunk on the
    token stream: the wake-time hidden state is content-addressed and
    cached on the amygdala service. The trainer asks the service for
    the hidden state by hash, then trains the heads against the
    hindsight label.
    """

    state_hash: str
    readout_kind: str  # "input" | "candidate"
    candidate_idx: int | None
    wake_signal: dict[str, float]
    label_kind: str  # "valence" | "arousal" | "novelty" | "interrupt_should_have_been"
    label_value: float
    rationale: str = ""

    def to_jsonl(self) -> str:
        return json.dumps(
            {
                "state_hash": self.state_hash,
                "readout_kind": self.readout_kind,
                "candidate_idx": self.candidate_idx,
                "wake_signal": self.wake_signal,
                "label_kind": self.label_kind,
                "label_value": self.label_value,
                "rationale": self.rationale,
            }
        )


def build_amygdala_dataset(trace_dir: Path) -> list[AmygdalaSample]:
    events = list(iter_events(trace_dir))
    by_id = _build_event_index(events)

    samples: list[AmygdalaSample] = []
    for ev in events:
        if ev.get("type") != "OutcomeLabel":
            continue
        data = ev.get("data") or {}
        label_kind = data.get("label_kind", "")
        if label_kind not in {
            "valence",
            "arousal",
            "novelty",
            "interrupt_should_have_been",
        }:
            continue
        subject_id = data.get("subject_event_id", "")
        subject = by_id.get(subject_id)
        if not subject or subject.get("type") != "AmygdalaReadout":
            continue
        sd = subject.get("data") or {}
        readout_kind = sd.get("kind", "input")
        candidate_idx = sd.get("idx")
        wake_signal = {
            "valence": float(sd.get("valence", 0.0)),
            "arousal": float(sd.get("arousal", 0.0)),
            "novelty": float(sd.get("novelty", 0.0)),
            "interrupt_strength": float(sd.get("interrupt_strength", 0.0)),
        }
        samples.append(
            AmygdalaSample(
                state_hash=sd.get("state_hash", ""),
                readout_kind=readout_kind,
                candidate_idx=candidate_idx,
                wake_signal=wake_signal,
                label_kind=label_kind,
                label_value=float(data.get("value", 0.0)),
                rationale=data.get("rationale", ""),
            )
        )
    return samples


# ---------------------------------------------------------------------------
# JSONL helpers used by the CLI
# ---------------------------------------------------------------------------


def write_jsonl(samples: Iterable[Any], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w") as f:
        for s in samples:
            f.write(s.to_jsonl())
            f.write("\n")
            n += 1
    return n
