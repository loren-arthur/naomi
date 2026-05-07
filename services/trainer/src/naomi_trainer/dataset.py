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
from typing import Any, Iterable, Iterator, Optional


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
    """Walk the trace and emit one `DpoSample` per (chosen, rejected) pair.

    When `ReflectionMode::Full` re-reflects on the same wake event
    multiple sleeps in a row, multiple `PlannerPreference` events can
    name the same `(chosen_event_id, rejected_event_id)` pair. We keep
    only the most recent — the older entries stay in the trace as audit
    history but are functionally superseded by current-Naomi's judgment.

    Skips preferences that reference event_ids we can't resolve (the
    Rust reflection module already drops unknown ids before writing,
    so this is belt-and-suspenders).
    """
    events = list(iter_events(trace_dir))
    by_id = _build_event_index(events)

    # Most-recent-wins by (chosen, rejected). `iter_events` yields in
    # daily-file then in-file order, which is monotonic by emission, so
    # later entries naturally overwrite earlier ones.
    latest_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for ev in events:
        if ev.get("type") != "PlannerPreference":
            continue
        data = ev.get("data") or {}
        chosen_id = data.get("chosen_event_id", "")
        rejected_id = data.get("rejected_event_id", "")
        if not chosen_id or not rejected_id:
            continue
        latest_by_pair[(chosen_id, rejected_id)] = ev

    samples: list[DpoSample] = []
    for (chosen_id, rejected_id), ev in latest_by_pair.items():
        data = ev.get("data") or {}
        chosen_ev = by_id.get(chosen_id)
        rejected_ev = by_id.get(rejected_id)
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


# Default character budget for a training window. Amygdala trunk is
# RWKV-7 0.4B with a BPE tokenizer; 4 chars ≈ 1 token is the standard
# rule of thumb, so 8192 chars ≈ 2048 tokens. Configurable per call.
DEFAULT_WINDOW_CHARS = 8192


@dataclass
class AmygdalaSample:
    """One labeled training example for the amygdala.

    `window` is the rendered token stream the wake-time amygdala
    consumed in the events leading up to the readout. The service
    forwards this window through the trunk from initial state, runs the
    head named by `label_kind` on the resulting hidden, and steps
    against `label_value`. `anchor_event_id` is carried for logging /
    correlation only — pairs the sample back to its readout in trace.
    """

    anchor_event_id: str
    window: list[dict[str, str]]  # list of {"kind": str, "text": str}
    readout_kind: str  # "input" | "candidate" | "outcome"
    candidate_idx: int | None
    wake_signal: dict[str, float]
    label_kind: str  # "valence" | "arousal" | "novelty" | "interrupt_should_have_been"
    label_value: float
    rationale: str = ""

    def to_jsonl(self) -> str:
        return json.dumps(
            {
                "anchor_event_id": self.anchor_event_id,
                "window": self.window,
                "readout_kind": self.readout_kind,
                "candidate_idx": self.candidate_idx,
                "wake_signal": self.wake_signal,
                "label_kind": self.label_kind,
                "label_value": self.label_value,
                "rationale": self.rationale,
            }
        )


def build_amygdala_dataset(
    trace_dir: Path,
    window_chars: int = DEFAULT_WINDOW_CHARS,
) -> list[AmygdalaSample]:
    """Walk the trace and emit one `AmygdalaSample` per `(subject, kind)`.

    For each labeled `AmygdalaReadout`, builds a training window of
    rendered events that preceded the readout in trace order, capped at
    `window_chars` (newest events kept; oldest dropped first). Each
    rendered event mirrors `agent/src/render.rs::render_for_amygdala`
    via `naomi_trainer.render`.

    Re-reflection (`ReflectionMode::Full`) can produce multiple
    `OutcomeLabel` events for the same `(subject_event_id, label_kind)`
    across successive sleeps. We keep only the most recent — old
    judgments stay in the trace as audit history but don't drive
    training (current-Naomi's judgment of her past is what trains).
    """
    from .render import render_for_amygdala

    events = list(iter_events(trace_dir))
    by_id = _build_event_index(events)

    # Pre-render each event once and remember its trace position. Events
    # the amygdala doesn't consume (its own readouts, structural
    # markers) get None and are skipped during window construction but
    # kept in the position index so subject lookups still work.
    rendered: list[Optional[tuple[str, str]]] = [
        render_for_amygdala(ev) for ev in events
    ]
    pos_by_id: dict[str, int] = {
        ev["event_id"]: i for i, ev in enumerate(events) if "event_id" in ev
    }

    # Most-recent-wins by (subject_event_id, label_kind). iter_events
    # yields in monotonic emission order so later entries overwrite.
    latest_by_subject: dict[tuple[str, str], dict[str, Any]] = {}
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
        if not subject_id:
            continue
        latest_by_subject[(subject_id, label_kind)] = ev

    samples: list[AmygdalaSample] = []
    for (subject_id, label_kind), ev in latest_by_subject.items():
        data = ev.get("data") or {}
        subject = by_id.get(subject_id)
        if not subject or subject.get("type") != "AmygdalaReadout":
            continue
        anchor_pos = pos_by_id.get(subject_id)
        if anchor_pos is None:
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
        window = _build_window(rendered, anchor_pos, window_chars)
        samples.append(
            AmygdalaSample(
                anchor_event_id=subject_id,
                window=window,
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
# Replay sampling
# ---------------------------------------------------------------------------


@dataclass
class ReplaySample:
    """One unsupervised replay window. Just a list of rendered events
    sampled uniformly across history; the service forwards it through
    the trunk and computes next-token CE for forgetting protection."""

    window: list[dict[str, str]]

    def to_jsonl(self) -> str:
        return json.dumps({"window": self.window})


def build_replay_samples(
    trace_dir: Path,
    n_samples: int,
    window_chars: int = DEFAULT_WINDOW_CHARS,
    rng_seed: Optional[int] = None,
) -> list[ReplaySample]:
    """Sample `n_samples` replay windows uniformly from the consumed
    event stream across the entire trace history.

    Each window is built by picking a random anchor position among
    consumed events and walking backwards `window_chars` worth of
    rendered text — same window-construction logic as labeled samples,
    minus the label. Sampling is uniform across history (no salience
    weighting) because amygdala-flagged events aren't trustworthy until
    the amygdala is itself trained — biasing replay by them would just
    fit to noise.
    """
    import random
    from .render import render_for_amygdala

    events = list(iter_events(trace_dir))
    rendered: list[Optional[tuple[str, str]]] = [
        render_for_amygdala(ev) for ev in events
    ]
    consumed_positions = [i for i, r in enumerate(rendered) if r is not None]
    if not consumed_positions or n_samples <= 0:
        return []

    rng = random.Random(rng_seed) if rng_seed is not None else random.Random()
    samples: list[ReplaySample] = []
    for _ in range(n_samples):
        anchor_pos = rng.choice(consumed_positions)
        # +1 so the window includes the anchor itself.
        window = _build_window(rendered, anchor_pos + 1, window_chars)
        if window:
            samples.append(ReplaySample(window=window))
    return samples


def _build_window(
    rendered: list[Optional[tuple[str, str]]],
    anchor_pos: int,
    char_budget: int,
) -> list[dict[str, str]]:
    """Walk rendered events backwards from `anchor_pos - 1`, collecting
    the most recent ones whose total text length fits in `char_budget`.
    Returns them in chronological order (oldest first), shaped for
    JSON serialization.

    Excludes the anchor itself — `AmygdalaReadout`s aren't consumed by
    the trunk, so they never render. Including the anchor is harmless
    but vacuous.
    """
    collected: list[tuple[str, str]] = []
    used = 0
    i = anchor_pos - 1
    while i >= 0:
        item = rendered[i]
        i -= 1
        if item is None:
            continue
        kind, text = item
        cost = len(text)
        if used + cost > char_budget and collected:
            break
        collected.append(item)
        used += cost
    collected.reverse()
    return [{"kind": k, "text": t} for k, t in collected]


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
