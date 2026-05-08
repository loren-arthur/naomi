"""Shared in-memory state digested from the trace event stream.

Screens and widgets observe `AppState` via `state.subscribe(callback)`. The
callback is invoked once per event (after digestion) so widgets can re-render
their slice. Keeping a single state object — rather than each widget filtering
the firehose — lets us bound memory (capped deques) in one place.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

# Strip blocks (including the tags) from raw model output to recover
# what Naomi said *to the user*. DOTALL so blocks may span lines.
_TOOL_CALL_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)
# Paired think block.
_THINK_PAIR_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
# Orphan close: Qwen3-Thinking's chat template prepends `<think>`
# implicitly, so the model's output often contains only `</think>`.
# Treat everything up to and including the close as thinking.
_THINK_ORPHAN_CLOSE_RE = re.compile(r"\A.*?</think>", re.DOTALL)
# Orphan open with no close: truncated mid-thought. Drop from `<think>`
# to end-of-string rather than surface partial thinking.
_THINK_ORPHAN_OPEN_RE = re.compile(r"<think>.*\Z", re.DOTALL)


def _extract_user_facing_text(raw: str) -> str:
    """Strip `<think>` and `<tool_call>` blocks from a planner emission.

    Mirrors `cycle::extract_user_facing_text` on the Rust side: anything
    left over is what the user reads. Empty when the model thought +
    acted with no narration.
    """
    out = _TOOL_CALL_RE.sub("", raw)
    out = _THINK_PAIR_RE.sub("", out)
    # Apply orphan-close before orphan-open: the close form anchors at
    # start-of-string, so it only fires if no `<think>` opener already
    # got stripped above.
    if "</think>" in out:
        out = _THINK_ORPHAN_CLOSE_RE.sub("", out, count=1)
    if "<think>" in out:
        out = _THINK_ORPHAN_OPEN_RE.sub("", out, count=1)
    return out.strip()


def _parse_ts(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        # RFC3339 with nanoseconds — strip trailing Z and any sub-microsecond
        # precision since fromisoformat in 3.11 only handles microseconds.
        s2 = s.rstrip("Z")
        if "." in s2:
            head, frac = s2.split(".", 1)
            frac = frac[:6]
            s2 = f"{head}.{frac}"
        return datetime.fromisoformat(s2)
    except ValueError:
        return None


@dataclass
class ChatLine:
    who: str  # "user" | "naomi"
    text: str
    ts: datetime | None = None
    # Optimistic-render state for user-sent lines: `pending` is set when
    # the TUI shows the line locally before the daemon has echoed it
    # back via the trace; `failed` is set when the POST /input call
    # errored. Both flags clear once an Observation with matching text
    # confirms the message landed.
    pending: bool = False
    failed: bool = False


@dataclass
class PlanState:
    plan_id: str = ""
    goal: str = ""
    steps: list[dict[str, Any]] = field(default_factory=list)
    # step_index -> "current" | "pending" | "done"
    step_status: dict[int, str] = field(default_factory=dict)


@dataclass
class NeuromodState:
    arousal: float = 0.0
    mode: str = "wake"
    context_pressure: float = 0.0


# Phases the sleep orchestrator emits start/end pairs for. Listed in
# the order they execute so the SleepScreen can render the strip
# left-to-right with the right phase highlighted.
SLEEP_PHASE_ORDER = ("reflection", "training", "merge", "shy")


@dataclass
class HeadProgress:
    """Per-head training trace: step counters + a running loss series.

    Indexed by `head` (`planner_dpo`, `amygdala_heads`, etc.). The
    SleepScreen plots `losses` against `steps` for each head it has
    seen this cycle.
    """

    head: str
    steps: list[int] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    last_metrics: dict[str, float] = field(default_factory=dict)
    last_step: int | None = None
    last_total: int | None = None

    def push(self, step: int | None, total: int | None, metrics: dict[str, float]) -> None:
        if metrics:
            self.last_metrics = dict(metrics)
        if step is not None:
            self.last_step = step
        if total is not None:
            self.last_total = total
        # Plot loss against the step axis when both are known. Falls
        # back to "next index" so a metrics-only stream still plots.
        loss = metrics.get("loss") if metrics else None
        if loss is not None:
            x = step if step is not None else (self.steps[-1] + 1 if self.steps else 0)
            self.steps.append(int(x))
            self.losses.append(float(loss))


@dataclass
class SleepState:
    """In-flight sleep cycle. Reset on `SleepCycleStart`, archived on
    `SleepCycleEnd`. The SleepScreen reads this directly and re-renders
    on each `SleepPhase` / `SleepProgress` notification.
    """

    active: bool = False
    cycle_id: str = ""
    started_at: datetime | None = None
    # Phase state. `current_phase` is the most recent one to fire a
    # Start without a matching End. `phase_status` maps phase →
    # "running" | "ok" | "err" so completed/skipped phases render
    # distinctly from the in-flight one.
    current_phase: str = ""
    current_head: str | None = None
    phase_status: dict[str, str] = field(default_factory=dict)
    phase_notes: dict[str, str] = field(default_factory=dict)
    # Per-head training traces, keyed by head name.
    heads: dict[str, HeadProgress] = field(default_factory=dict)
    # Reflection batch counter (no head — phase-level metric).
    reflection_step: int | None = None
    reflection_total: int | None = None
    # Merge progress. Sub-step (1=load, 2=convert, 3=quantize) plus
    # the most recent quantize percentage. `merge_message` is the
    # human-readable label for the active sub-step.
    merge_step: int | None = None
    merge_total: int | None = None
    merge_pct: float | None = None
    merge_message: str = ""
    # Last 200 progress/phase messages — rendered as a RichLog tail.
    log: deque[str] = field(default_factory=lambda: deque(maxlen=200))


class AppState:
    """Holds the most recent slice of trace events the UI cares about.

    Bounded — each list/deque has a hard cap so a long-running session
    doesn't grow unbounded. Widgets render against these structures.
    """

    CHAT_CAP = 1000
    EXECUTOR_LOG_CAP = 200
    EPISODE_CAP = 50
    THINKING_CAP = 200
    EVENT_CAP = 500  # raw event ring for debugging
    # Bounded set of recently-seen `event_id`s used to dedupe the seam
    # between server-side backfill and the live broadcast, and any
    # overlap on reconnect. Sized well above any plausible backfill so a
    # full backfill fits without losing dedupe coverage.
    SEEN_IDS_CAP = 8000

    def __init__(self) -> None:
        self.chat: deque[ChatLine] = deque(maxlen=self.CHAT_CAP)
        self.neuromod = NeuromodState()
        self.plan = PlanState()
        self.sleep = SleepState()
        self.executor_log: deque[dict[str, Any]] = deque(maxlen=self.EXECUTOR_LOG_CAP)
        # Each entry: full EpisodeWrite dict + parsed ts.
        self.episodes: deque[dict[str, Any]] = deque(maxlen=self.EPISODE_CAP)
        # Each entry: {"source": "planner"|"reflection", "text": str, "ts": dt}
        self.thinking: deque[dict[str, Any]] = deque(maxlen=self.THINKING_CAP)
        # Recent raw events for catch-all display.
        self.raw_events: deque[dict[str, Any]] = deque(maxlen=self.EVENT_CAP)

        self._subs: list[Callable[[dict[str, Any]], None]] = []
        # FIFO of event_ids paired with a membership-check shadow. When
        # the FIFO fills, we drop the oldest id from both structures so
        # memory stays bounded.
        self._seen_order: deque[str] = deque()
        self._seen_set: set[str] = set()

    # Synthetic event types emitted by local-only state mutations (no
    # `event_id`, no trace counterpart). The chat pane subscribes to
    # these to redraw on optimistic-state transitions.
    LOCAL_CHAT_EVENT = "_local_chat"

    def subscribe(self, fn: Callable[[dict[str, Any]], None]) -> None:
        self._subs.append(fn)

    def unsubscribe(self, fn: Callable[[dict[str, Any]], None]) -> None:
        try:
            self._subs.remove(fn)
        except ValueError:
            pass

    def _notify(self, ev: dict[str, Any]) -> None:
        for fn in list(self._subs):
            try:
                fn(ev)
            except Exception:  # noqa: BLE001 — UI callbacks must not break ingestion
                pass

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest(self, ev: dict[str, Any]) -> None:
        # Dedupe by event_id. The daemon emits backfill before the live
        # stream and may overlap at the seam (or on reconnect) — without
        # this guard, chat lines and executor entries would duplicate.
        ev_id = ev.get("event_id")
        if isinstance(ev_id, str):
            if ev_id in self._seen_set:
                return
            self._seen_set.add(ev_id)
            self._seen_order.append(ev_id)
            if len(self._seen_order) > self.SEEN_IDS_CAP:
                old = self._seen_order.popleft()
                self._seen_set.discard(old)

        self.raw_events.append(ev)
        kind = ev.get("type")
        data = ev.get("data") or {}
        ts = _parse_ts(ev.get("timestamp_wall"))

        handler = _HANDLERS.get(kind)
        if handler is not None:
            handler(self, ev, data, ts)

        self._notify(ev)

    # ------------------------------------------------------------------
    # Optimistic chat helpers
    # ------------------------------------------------------------------

    def add_optimistic_user_chat(self, text: str, ts: datetime | None = None) -> ChatLine:
        """Append a user chat line in `pending` state and notify subscribers.

        The TUI calls this immediately when the user submits an input,
        before POST /input completes — so the chat shows the message
        right away. The daemon's Observation echo will later confirm
        it via `confirm_pending_user_chat`.
        """
        line = ChatLine(who="user", text=text, ts=ts or datetime.now(), pending=True)
        self.chat.append(line)
        self._notify({"type": self.LOCAL_CHAT_EVENT})
        return line

    def confirm_pending_user_chat(self, text: str, ts: datetime | None) -> bool:
        """Clear `pending` on the oldest matching user line; return True if found."""
        for line in self.chat:
            if line.who == "user" and line.pending and line.text == text:
                line.pending = False
                line.failed = False
                if ts is not None:
                    line.ts = ts
                return True
        return False

    def mark_optimistic_failed(self, line: ChatLine) -> None:
        line.pending = False
        line.failed = True
        self._notify({"type": self.LOCAL_CHAT_EVENT})

    # Note: handlers below are module-level functions that take state as
    # first arg. This keeps the dispatch table flat and easy to read.


# ---------------------------------------------------------------------------
# Per-event handlers
# ---------------------------------------------------------------------------


def _handle_observation(state: AppState, ev: dict[str, Any], data: dict[str, Any], ts) -> None:
    channel = data.get("channel")
    raw = data.get("raw") or {}
    if channel == "chat":
        text = raw.get("text") if isinstance(raw, dict) else None
        if not text:
            return
        text_s = str(text)
        # If the TUI optimistically rendered this message before POST
        # /input round-tripped, clear its pending flag instead of
        # appending a duplicate. Backfill / replays from other clients
        # fall through to the append branch.
        if state.confirm_pending_user_chat(text_s, ts):
            return
        state.chat.append(ChatLine(who="user", text=text_s, ts=ts))
        return
    if channel == "tool_result" and isinstance(raw, dict):
        # Async tool completions (today: only `python`) arrive as Observations,
        # not as ExecutorResult events — the orchestrator's job_registry tees
        # the completion through the standard observation pipeline. Fold it
        # into executor_log under phase="result" so the TasksPane aggregator
        # can pair it with the earlier ExecutorCall and flip the marker from
        # running → done/error.
        state.executor_log.append(
            {
                "ts": ts,
                "tool": raw.get("tool"),
                "output": raw.get("output"),
                "error": raw.get("error"),
                "latency_ms": raw.get("latency_ms"),
                "job_id": raw.get("job_id"),
                "phase": "result",
            }
        )
        # Re-use the same plan-cursor logic the sync path uses, so the
        # plan widget also advances when an async step completes.
        step_idx = _infer_step_for_result(state, {
            "job_id": raw.get("job_id"),
            "tool": raw.get("tool"),
        })
        if step_idx is not None and state.plan.steps:
            state.plan.step_status[step_idx] = "done"
            for i in range(len(state.plan.steps)):
                cur = state.plan.step_status.get(i, "pending")
                if cur == "pending":
                    state.plan.step_status[i] = "current"
                    break
        return


def _handle_executor_call(state: AppState, ev: dict[str, Any], data: dict[str, Any], ts) -> None:
    tool = data.get("tool")
    args = data.get("args") or {}
    state.executor_log.append(
        {
            "ts": ts,
            "tool": tool,
            "args": args,
            "kind": data.get("kind"),
            "step_index": data.get("step_index"),
            "job_id": data.get("job_id"),
            "phase": "call",
        }
    )


def _handle_executor_result(state: AppState, ev: dict[str, Any], data: dict[str, Any], ts) -> None:
    tool = data.get("tool")
    state.executor_log.append(
        {
            "ts": ts,
            "tool": tool,
            "output": data.get("output"),
            "error": data.get("error"),
            "latency_ms": data.get("latency_ms"),
            "job_id": data.get("job_id"),
            "phase": "result",
        }
    )
    # Plan cursor: when we see a result for an external/async step, mark
    # that step done. The next pending step becomes "current".
    # ExecutorResult itself doesn't carry step_index; we infer by walking
    # back through executor_log to the matching call.
    step_idx = _infer_step_for_result(state, data)
    if step_idx is not None and state.plan.steps:
        state.plan.step_status[step_idx] = "done"
        # Re-derive current = first step not done and not pending-async.
        for i in range(len(state.plan.steps)):
            cur = state.plan.step_status.get(i, "pending")
            if cur == "pending":
                state.plan.step_status[i] = "current"
                break


def _infer_step_for_result(state: AppState, result_data: dict[str, Any]) -> int | None:
    job_id = result_data.get("job_id")
    tool = result_data.get("tool")
    # Walk back through recent calls.
    for entry in reversed(state.executor_log):
        if entry.get("phase") != "call":
            continue
        if job_id and entry.get("job_id") == job_id:
            return entry.get("step_index")
        if entry.get("tool") == tool and entry.get("step_index") is not None:
            return entry.get("step_index")
    return None


def _handle_plan_commit(state: AppState, ev: dict[str, Any], data: dict[str, Any], ts) -> None:
    plan = data.get("plan") or {}
    steps = plan.get("steps") or []
    state.plan = PlanState(
        plan_id=plan.get("plan_id", ""),
        goal=plan.get("goal", ""),
        steps=list(steps),
        step_status={},
    )
    # Step 0 starts as current; rest pending. Async detection happens as
    # ExecutorCalls arrive.
    if steps:
        state.plan.step_status[0] = "current"
        for i in range(1, len(steps)):
            state.plan.step_status[i] = "pending"


def _handle_neuromod(state: AppState, ev: dict[str, Any], data: dict[str, Any], ts) -> None:
    state.neuromod = NeuromodState(
        arousal=float(data.get("arousal", 0.0)),
        mode=str(data.get("mode", "wake")),
        context_pressure=float(data.get("context_pressure", 0.0)),
    )


def _handle_episode_write(state: AppState, ev: dict[str, Any], data: dict[str, Any], ts) -> None:
    state.episodes.append({**data, "ts": ts})


def _handle_planner_proposal(
    state: AppState, ev: dict[str, Any], data: dict[str, Any], ts
) -> None:
    text = data.get("reasoning_text") or ""
    if not text:
        return
    # Empty `candidates` signals a no-op emission — either the model
    # chose to stay idle (pure prose, no tool calls) or every tool call
    # it tried to emit failed validation. Both shapes are useful in the
    # thinking pane, but should be distinguishable from a real plan
    # proposal so we can tell "thinking but not acting" apart from
    # "tried and failed."
    candidates = data.get("candidates") or []
    if not candidates:
        source = "planner (idle)"
    else:
        source = "planner"
    state.thinking.append({"source": source, "text": text, "ts": ts})
    # Anything outside `<think>` and `<tool_call>` is what Naomi said to
    # the user. Surface it in chat. The cycle handles persistence; here
    # we only render.
    speech = _extract_user_facing_text(text)
    if speech:
        state.chat.append(ChatLine(who="naomi", text=speech, ts=ts))


def _handle_reflection(state: AppState, ev: dict[str, Any], data: dict[str, Any], ts) -> None:
    text = data.get("reasoning_text") or ""
    if text:
        state.thinking.append({"source": "reflection", "text": text, "ts": ts})


def _handle_async_step_marker(
    state: AppState, ev: dict[str, Any], data: dict[str, Any], ts
) -> None:
    # ExecutorCall with kind=async marks the step as in-flight.
    kind = data.get("kind")
    step_idx = data.get("step_index")
    if kind == "async" and step_idx is not None and state.plan.steps:
        state.plan.step_status[step_idx] = "async"


def _handle_sleep_cycle_start(
    state: AppState, ev: dict[str, Any], data: dict[str, Any], ts
) -> None:
    # Fresh cycle — wipe whatever was in `sleep` from the prior run so
    # the SleepScreen plot doesn't carry over loss curves from a
    # previous DPO into the new one.
    state.sleep = SleepState(
        active=True,
        cycle_id=str(ev.get("cycle_id", "")),
        started_at=ts,
    )


def _handle_sleep_cycle_end(
    state: AppState, ev: dict[str, Any], data: dict[str, Any], ts
) -> None:
    state.sleep.active = False
    # Leave the rest of `sleep` populated so the SleepScreen can
    # finish rendering the last frame before being popped. The next
    # SleepCycleStart will reset it.


def _handle_sleep_phase(
    state: AppState, ev: dict[str, Any], data: dict[str, Any], ts
) -> None:
    phase = str(data.get("phase", ""))
    head = data.get("head")
    status = str(data.get("status", ""))
    note = data.get("note") or ""
    if status == "start":
        state.sleep.current_phase = phase
        state.sleep.current_head = head
        state.sleep.phase_status[phase] = "running"
    elif status == "end_ok":
        state.sleep.phase_status[phase] = "ok"
        if note:
            state.sleep.phase_notes[phase] = note
        if state.sleep.current_phase == phase:
            state.sleep.current_phase = ""
            state.sleep.current_head = None
    elif status == "end_err":
        state.sleep.phase_status[phase] = "err"
        if note:
            state.sleep.phase_notes[phase] = note
        if state.sleep.current_phase == phase:
            state.sleep.current_phase = ""
            state.sleep.current_head = None
    head_label = f"[{head}]" if head else ""
    state.sleep.log.append(f"{phase}{head_label} {status} {note}".rstrip())


def _handle_sleep_progress(
    state: AppState, ev: dict[str, Any], data: dict[str, Any], ts
) -> None:
    phase = str(data.get("phase", ""))
    head = data.get("head")
    step = data.get("step")
    total = data.get("total")
    metrics = data.get("metrics") or {}
    message = data.get("message") or ""
    if phase == "training" and head:
        bucket = state.sleep.heads.get(head)
        if bucket is None:
            bucket = HeadProgress(head=head)
            state.sleep.heads[head] = bucket
        bucket.push(step, total, metrics)
    elif phase == "reflection":
        if step is not None:
            state.sleep.reflection_step = int(step)
        if total is not None:
            state.sleep.reflection_total = int(total)
    elif phase == "merge":
        if step is not None:
            state.sleep.merge_step = int(step)
        if total is not None:
            state.sleep.merge_total = int(total)
        if "pct" in metrics:
            state.sleep.merge_pct = float(metrics["pct"])
        if message:
            state.sleep.merge_message = message
    bits = []
    if step is not None and total is not None:
        bits.append(f"{step}/{total}")
    if metrics:
        bits.append(" ".join(f"{k}={v:.4g}" for k, v in metrics.items()))
    if message:
        bits.append(message)
    head_label = f"[{head}]" if head else ""
    state.sleep.log.append(f"{phase}{head_label} {' '.join(bits)}".rstrip())


_HANDLERS: dict[str, Callable[..., None]] = {
    "Observation": _handle_observation,
    "ExecutorCall": lambda s, ev, d, ts: (
        _handle_executor_call(s, ev, d, ts),
        _handle_async_step_marker(s, ev, d, ts),
    ),
    "ExecutorResult": _handle_executor_result,
    "PlanCommit": _handle_plan_commit,
    "NeuromodSnapshot": _handle_neuromod,
    "EpisodeWrite": _handle_episode_write,
    "PlannerProposal": _handle_planner_proposal,
    "Reflection": _handle_reflection,
    "SleepCycleStart": _handle_sleep_cycle_start,
    "SleepCycleEnd": _handle_sleep_cycle_end,
    "SleepPhase": _handle_sleep_phase,
    "SleepProgress": _handle_sleep_progress,
}
