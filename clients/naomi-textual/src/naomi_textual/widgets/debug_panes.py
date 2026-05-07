"""Debug-screen panels: neuromod, current plan, executor log, amygdala, last episode."""

from __future__ import annotations

import json
from typing import Any

from textual.binding import Binding
from textual.widgets import RichLog

from ..state import AppState

VIM_BINDINGS = [
    Binding("j", "scroll_down", "down", show=False),
    Binding("k", "scroll_up", "up", show=False),
    Binding("ctrl+d", "scroll_down_half", "page down", show=False),
    Binding("ctrl+u", "scroll_up_half", "page up", show=False),
    Binding("g,g", "scroll_home", "top", show=False),
    Binding("shift+g", "scroll_end", "bottom", show=False),
]


class _ScrollLog(RichLog):
    BINDINGS = VIM_BINDINGS

    def action_scroll_down_half(self) -> None:
        self.scroll_relative(y=max(1, self.size.height // 2))

    def action_scroll_up_half(self) -> None:
        self.scroll_relative(y=-max(1, self.size.height // 2))


class NeuromodPane(_ScrollLog):
    DEFAULT_CSS = """
    NeuromodPane { border: solid $primary; padding: 0 1; }
    """

    def __init__(self, state: AppState, **kwargs) -> None:
        super().__init__(wrap=True, markup=True, **kwargs)
        self._state = state
        self.border_title = "neuromod"

    def on_mount(self) -> None:
        self._render()
        self._state.subscribe(self._on_event)
        self.set_interval(0.5, self._render)

    def _on_event(self, ev: dict) -> None:
        if ev.get("type") == "NeuromodSnapshot":
            self._render()

    def _render(self) -> None:
        self.clear()
        n = self._state.neuromod
        bar_arousal = _bar(n.arousal, lo=0.0, hi=1.0, width=20)
        bar_pressure = _bar(n.context_pressure, lo=0.0, hi=1.0, width=20)
        self.write(f"mode             : [bold]{n.mode}[/bold]")
        self.write(f"arousal          : {n.arousal:+.3f}  {bar_arousal}")
        self.write(f"context_pressure : {n.context_pressure:.3f}  {bar_pressure}")


class PlanPane(_ScrollLog):
    DEFAULT_CSS = """
    PlanPane { border: solid $primary; padding: 0 1; }
    """

    def __init__(self, state: AppState, **kwargs) -> None:
        super().__init__(wrap=True, markup=True, **kwargs)
        self._state = state
        self.border_title = "current plan"

    def on_mount(self) -> None:
        self._render()
        self._state.subscribe(self._on_event)

    def _on_event(self, ev: dict) -> None:
        if ev.get("type") in {"PlanCommit", "ExecutorCall", "ExecutorResult"}:
            self._render()
            return
        # Async completions don't fire ExecutorResult — they arrive as
        # tool_result Observations. Refresh on those too so a step's
        # current → done transition shows up live.
        if ev.get("type") == "Observation":
            data = ev.get("data") or {}
            if data.get("channel") == "tool_result":
                self._render()

    def _render(self) -> None:
        self.clear()
        plan = self._state.plan
        if not plan.steps:
            self.write("[dim](no plan committed)[/dim]")
            return
        self.write(f"[bold]plan_id[/bold]: {plan.plan_id}")
        self.write(f"[bold]goal[/bold]   : {plan.goal or '(empty)'}")
        for i, step in enumerate(plan.steps):
            status = plan.step_status.get(i, "pending")
            action = step.get("action") or {}
            tool = action.get("tool_name", "?")
            args = action.get("args") or {}
            reason = step.get("reason") or args.get("reason") or ""
            arg_brief = _brief(args)
            self.write(f"[{i}] [{status}] [bold]{tool}[/bold] {arg_brief}")
            if reason:
                self.write(f"    [dim]reason: {reason}[/dim]")


class ExecutorLogPane(_ScrollLog):
    DEFAULT_CSS = """
    ExecutorLogPane { border: solid $primary; padding: 0 1; }
    """

    def __init__(self, state: AppState, **kwargs) -> None:
        super().__init__(wrap=True, markup=True, **kwargs)
        self._state = state
        self._seen = 0
        self.border_title = "executor log"

    def on_mount(self) -> None:
        for entry in self._state.executor_log:
            self._render_entry(entry)
        self._seen = len(self._state.executor_log)
        self._state.subscribe(self._on_event)

    def _on_event(self, ev: dict) -> None:
        log = self._state.executor_log
        if len(log) <= self._seen:
            # deque may have rotated; cap _seen to avoid double-reading
            if len(log) < self._seen:
                self._seen = len(log)
            return
        new = list(log)[self._seen :]
        self._seen = len(log)
        for entry in new:
            self._render_entry(entry)

    def _render_entry(self, entry: dict[str, Any]) -> None:
        ts = entry.get("ts")
        ts_s = ts.strftime("%H:%M:%S") if ts else "        "
        phase = entry.get("phase")
        tool = entry.get("tool", "?")
        if phase == "call":
            kind = entry.get("kind") or "?"
            si = entry.get("step_index")
            si_s = f"[{si}]" if si is not None else ""
            args = entry.get("args") or {}
            self.write(f"[dim]{ts_s}[/dim] → {tool}{si_s} ({kind}) {_brief(args)}")
        else:
            err = entry.get("error")
            lat = entry.get("latency_ms")
            if err:
                kind = err.get("kind", "?")
                msg = err.get("message", "")
                self.write(f"[dim]{ts_s}[/dim] [red]✗[/red] {tool} {lat}ms {kind}: {msg}")
            else:
                out_brief = _brief(entry.get("output"), limit=80)
                self.write(f"[dim]{ts_s}[/dim] [green]✓[/green] {tool} {lat}ms {out_brief}")


class AmygdalaPane(_ScrollLog):
    DEFAULT_CSS = """
    AmygdalaPane { border: solid $primary; padding: 0 1; }
    """

    def __init__(self, state: AppState, **kwargs) -> None:
        super().__init__(wrap=True, markup=True, **kwargs)
        self._state = state
        self._seen = 0
        self.border_title = "amygdala (recent episodes)"

    def on_mount(self) -> None:
        for ep in self._state.episodes:
            self._render_ep(ep)
        self._seen = len(self._state.episodes)
        self._state.subscribe(self._on_event)

    def _on_event(self, ev: dict) -> None:
        if ev.get("type") != "EpisodeWrite":
            return
        log = self._state.episodes
        if len(log) <= self._seen:
            if len(log) < self._seen:
                self._seen = len(log)
            return
        new = list(log)[self._seen :]
        self._seen = len(log)
        for ep in new:
            self._render_ep(ep)

    def _render_ep(self, ep: dict[str, Any]) -> None:
        ts = ep.get("ts")
        ts_s = ts.strftime("%H:%M:%S") if ts else "        "
        action = (ep.get("action") or {}).get("tool_name", "?")
        i = ep.get("input_signal") or {}
        c = ep.get("candidate_signal") or {}
        o = ep.get("outcome_signal") or {}
        rp = ep.get("replay_priority", 0.0)
        self.write(
            f"[dim]{ts_s}[/dim] [bold]{action}[/bold] "
            f"i={_sig(i)} c={_sig(c)} o={_sig(o)} "
            f"rp={rp:.2f}"
        )


class LastEpisodePane(_ScrollLog):
    DEFAULT_CSS = """
    LastEpisodePane { border: solid $primary; padding: 0 1; }
    """

    def __init__(self, state: AppState, **kwargs) -> None:
        super().__init__(wrap=True, markup=True, **kwargs)
        self._state = state
        self.border_title = "last episode"

    def on_mount(self) -> None:
        self._render()
        self._state.subscribe(self._on_event)

    def _on_event(self, ev: dict) -> None:
        if ev.get("type") == "EpisodeWrite":
            self._render()

    def _render(self) -> None:
        self.clear()
        if not self._state.episodes:
            self.write("[dim](no episodes yet)[/dim]")
            return
        ep = self._state.episodes[-1]
        action = ep.get("action") or {}
        tool = action.get("tool_name", "?")
        args = action.get("args") or {}
        reason = ep.get("reason") or ""
        self.write(f"[bold]action[/bold]: {tool} {_brief(args)}")
        self.write(f"[bold]reason[/bold]: {reason}")
        self.write(f"[bold]input   [/bold]: {_sig(ep.get('input_signal') or {})}")
        self.write(f"[bold]candidate[/bold]: {_sig(ep.get('candidate_signal') or {})}")
        self.write(f"[bold]outcome [/bold]: {_sig(ep.get('outcome_signal') or {})}")
        self.write(f"[bold]replay_priority[/bold]: {ep.get('replay_priority', 0.0):.3f}")
        goals = ep.get("goals_snapshot") or ""
        if goals:
            goals_short = goals if len(goals) <= 200 else goals[:197] + "…"
            self.write(f"[bold]goals_snapshot[/bold]: {goals_short}")


# --------------------------------------------------------------------- helpers


def _bar(v: float, *, lo: float, hi: float, width: int) -> str:
    if hi <= lo:
        return ""
    frac = max(0.0, min(1.0, (v - lo) / (hi - lo)))
    filled = int(round(frac * width))
    return "[" + "█" * filled + "·" * (width - filled) + "]"


def _sig(s: dict[str, Any]) -> str:
    if not s:
        return "(none)"
    return (
        f"v={s.get('valence', 0.0):+.2f} "
        f"a={s.get('arousal', 0.0):.2f} "
        f"n={s.get('novelty', 0.0):.2f} "
        f"i={s.get('interrupt_strength', 0.0):.2f}"
    )


def _brief(v: Any, *, limit: int = 60) -> str:
    if v is None:
        return ""
    try:
        s = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
    except (TypeError, ValueError):
        s = str(v)
    s = s.replace("\n", " ")
    return s if len(s) <= limit else s[: limit - 1] + "…"
