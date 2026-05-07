"""Sleep screen — live view of an in-flight sleep cycle.

Auto-pushed by `app._switch_for_mode` when `NeuromodSnapshot.mode`
flips to `sleep`; auto-popped when it returns to `wake`. The user can
also reach it manually via Ctrl-4 / F4 (see app.BINDINGS).

Layout (top → bottom):
  - StatusHeader (shared with other screens; shows mode/arousal/ctx)
  - Phase strip — one chip per phase in `SLEEP_PHASE_ORDER`,
    coloured by run state (pending/running/ok/err)
  - Sub-status row — current phase + head + per-phase counters
    (reflection batch, training step, merge sub-step + percent)
  - PlotextPlot — loss curves, one series per training head seen
    this cycle. Empty until a training step lands.
  - RichLog — tailing JSONL message stream for raw inspection
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.reactive import reactive
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import ProgressBar, RichLog, Static
from textual_plotext import PlotextPlot

from ..state import SLEEP_PHASE_ORDER, AppState
from ..widgets.header import StatusHeader

if TYPE_CHECKING:
    pass


_PHASE_LABEL = {
    "reflection": "Reflection",
    "training": "Training",
    "merge": "Merge",
    "shy": "SHY",
}


class _PhaseStrip(Static):
    """Coloured chip strip — one per phase in fixed orchestration order."""

    DEFAULT_CSS = """
    _PhaseStrip { height: 1; padding: 0 1; }
    """

    def __init__(self, state: AppState, **kwargs) -> None:
        super().__init__("", **kwargs)
        self._state = state

    def render_str(self) -> str:
        parts: list[str] = []
        for phase in SLEEP_PHASE_ORDER:
            label = _PHASE_LABEL.get(phase, phase)
            status = self._state.sleep.phase_status.get(phase, "pending")
            color = {
                "pending": "grey50",
                "running": "yellow",
                "ok": "green",
                "err": "red",
            }.get(status, "white")
            marker = {
                "pending": "·",
                "running": "▶",
                "ok": "✓",
                "err": "✗",
            }.get(status, " ")
            chip = f"[{color}]{marker} {label}[/{color}]"
            if phase == self._state.sleep.current_phase:
                chip = f"[reverse]{chip}[/reverse]"
            parts.append(chip)
        return "  ".join(parts)

    def refresh_strip(self) -> None:
        self.update(self.render_str())


class _SubStatus(Static):
    """One-line summary of the in-flight phase: counters + last metrics."""

    DEFAULT_CSS = """
    _SubStatus { height: 1; padding: 0 1; color: $text-muted; }
    """

    def __init__(self, state: AppState, **kwargs) -> None:
        super().__init__("", **kwargs)
        self._state = state

    def refresh_status(self) -> None:
        s = self._state.sleep
        bits: list[str] = []
        if s.current_phase:
            label = _PHASE_LABEL.get(s.current_phase, s.current_phase)
            head = f"·{s.current_head}" if s.current_head else ""
            bits.append(f"[bold]{label}{head}[/bold]")
        if s.reflection_step is not None and s.reflection_total is not None:
            bits.append(f"reflection batch {s.reflection_step}/{s.reflection_total}")
        for head, hp in s.heads.items():
            if hp.last_step is not None and hp.last_total is not None:
                metric_bits = []
                for k in ("loss", "lr", "grad_norm", "epoch"):
                    if k in hp.last_metrics:
                        metric_bits.append(f"{k}={hp.last_metrics[k]:.4g}")
                metric_str = " ".join(metric_bits)
                bits.append(
                    f"{head} step {hp.last_step}/{hp.last_total}"
                    + (f" {metric_str}" if metric_str else "")
                )
        if s.merge_step is not None:
            tag = f"merge step {s.merge_step}"
            if s.merge_total:
                tag += f"/{s.merge_total}"
            if s.merge_pct is not None:
                tag += f" {s.merge_pct:.1f}%"
            if s.merge_message:
                tag += f" — {s.merge_message}"
            bits.append(tag)
        if not bits:
            bits.append("waiting for sleep cycle…")
        self.update("   ".join(bits))


class _MergeProgress(Widget):
    """Two-line progress block for the merge phase: sub-step bar +
    quantize-percent bar. Hidden until merge actually starts."""

    DEFAULT_CSS = """
    _MergeProgress { height: auto; padding: 0 1; }
    _MergeProgress > Horizontal { height: 1; }
    _MergeProgress .label { width: 12; color: $text-muted; }
    _MergeProgress ProgressBar { width: 1fr; }
    """

    def __init__(self, state: AppState, **kwargs) -> None:
        super().__init__(**kwargs)
        self._state = state

    def compose(self) -> ComposeResult:
        with Horizontal():
            yield Static("merge step", classes="label")
            yield ProgressBar(total=3, show_eta=False, id="merge-step")
        with Horizontal():
            yield Static("quantize %", classes="label")
            yield ProgressBar(total=100, show_eta=False, id="merge-pct")

    def refresh_progress(self) -> None:
        s = self._state.sleep
        try:
            step_bar = self.query_one("#merge-step", ProgressBar)
            pct_bar = self.query_one("#merge-pct", ProgressBar)
        except Exception:  # noqa: BLE001
            return
        if s.merge_total:
            step_bar.total = float(s.merge_total)
        step_bar.progress = float(s.merge_step or 0)
        pct_bar.progress = float(s.merge_pct or 0.0)


class _LossPlot(PlotextPlot):
    """Loss curves, one series per training head."""

    DEFAULT_CSS = """
    _LossPlot { height: 1fr; min-height: 12; }
    """

    def __init__(self, state: AppState, **kwargs) -> None:
        super().__init__(**kwargs)
        self._state = state

    def refresh_plot(self) -> None:
        plt = self.plt
        plt.clear_data()
        plt.clear_figure()
        plt.title("Training loss")
        plt.xlabel("step")
        plt.ylabel("loss")
        any_data = False
        for head, hp in self._state.sleep.heads.items():
            if hp.losses:
                # Cap series length so the plot stays readable when a
                # very long DPO run accumulates thousands of points.
                xs = hp.steps[-2000:]
                ys = hp.losses[-2000:]
                plt.plot(xs, ys, label=head, marker="dot")
                any_data = True
        if not any_data:
            plt.text("waiting for training step…", x=0.5, y=0.5, alignment="center")
        self.refresh()


class SleepScreen(Screen):
    """Live sleep-cycle dashboard. Owns its own subscription to
    `AppState`; the app's auto-push hook installs/removes this screen
    as the daemon's mode changes.
    """

    CSS = """
    SleepScreen { layout: vertical; }
    #phases { height: 1; }
    #substatus { height: 1; }
    _MergeProgress { height: 2; }
    _LossPlot { height: 2fr; }
    #log { height: 1fr; min-height: 6; border: solid $accent; }
    """

    # Reactive bump so child widgets can be told to re-render in one
    # batched refresh after each event ingest.
    tick: reactive[int] = reactive(0)

    def __init__(self, state: AppState) -> None:
        super().__init__()
        self._state = state

    def compose(self) -> ComposeResult:
        yield StatusHeader(self._state, id="header")
        yield _PhaseStrip(self._state, id="phases")
        yield _SubStatus(self._state, id="substatus")
        yield _MergeProgress(self._state, id="merge")
        yield _LossPlot(self._state, id="loss")
        yield RichLog(highlight=False, markup=False, wrap=False, id="log")

    def on_mount(self) -> None:
        self.query_one(StatusHeader).set_active("sleep")
        # Backfill the log with whatever's already in state.
        log = self.query_one("#log", RichLog)
        for line in self._state.sleep.log:
            log.write(line)
        self._refresh_all()
        self._state.subscribe(self._on_event)

    def on_unmount(self) -> None:
        self._state.unsubscribe(self._on_event)

    def _on_event(self, ev: dict) -> None:
        kind = ev.get("type")
        if kind not in (
            "SleepCycleStart",
            "SleepCycleEnd",
            "SleepPhase",
            "SleepProgress",
        ):
            return
        # Append the freshest log line (the handler put it on the deque
        # already; pull the tail rather than re-formatting).
        try:
            log = self.query_one("#log", RichLog)
            if self._state.sleep.log:
                log.write(self._state.sleep.log[-1])
        except Exception:  # noqa: BLE001
            pass
        # Coalesce visual refresh into the next frame so a burst of
        # progress events doesn't repaint the plot per-event.
        self.tick += 1
        self.call_after_refresh(self._refresh_all)

    def _refresh_all(self) -> None:
        try:
            self.query_one(_PhaseStrip).refresh_strip()
            self.query_one(_SubStatus).refresh_status()
            self.query_one(_MergeProgress).refresh_progress()
            self.query_one(_LossPlot).refresh_plot()
        except Exception:  # noqa: BLE001
            pass
