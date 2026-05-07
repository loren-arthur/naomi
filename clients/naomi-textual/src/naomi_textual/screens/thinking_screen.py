"""Thinking screen: full-screen scrollback of model reasoning prose.

The daemon does not currently emit a dedicated "raw model thinking"
event. We aggregate the next-best signals: `PlannerProposal.reasoning_text`
(the planner's chain-of-thought when proposing a plan) and
`Reflection.reasoning_text` (the sleep-time judge's prose). If/when a
dedicated event lands, hook it into `state._handle_*` and the queue here
will render it automatically.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import RichLog

from ..state import AppState
from ..widgets.header import StatusHeader


class ThinkingPane(RichLog):
    BINDINGS = [
        Binding("j", "scroll_down", "down", show=False),
        Binding("k", "scroll_up", "up", show=False),
        Binding("ctrl+d", "scroll_down_half", "page down", show=False),
        Binding("ctrl+u", "scroll_up_half", "page up", show=False),
        Binding("g,g", "scroll_home", "top", show=False),
        Binding("shift+g", "scroll_end", "bottom", show=False),
    ]

    DEFAULT_CSS = """
    ThinkingPane {
        border: solid $primary;
        padding: 0 1;
    }
    """

    def __init__(self, state: AppState, **kwargs) -> None:
        super().__init__(wrap=True, markup=True, highlight=False, **kwargs)
        self._state = state
        self._seen = 0
        self.border_title = "thinking (planner + reflection)"

    def on_mount(self) -> None:
        if not self._state.thinking:
            self.write(
                "[dim](no thinking surfaced yet — derived from "
                "PlannerProposal.reasoning_text and Reflection.reasoning_text)[/dim]"
            )
        for t in self._state.thinking:
            self._render(t)
        self._seen = len(self._state.thinking)
        self._state.subscribe(self._on_event)

    def _on_event(self, ev: dict) -> None:
        log = self._state.thinking
        if len(log) <= self._seen:
            if len(log) < self._seen:
                self._seen = len(log)
            return
        new = list(log)[self._seen :]
        self._seen = len(log)
        for t in new:
            self._render(t)

    def _render(self, t: dict) -> None:
        ts = t.get("ts")
        ts_s = ts.strftime("%H:%M:%S") if ts else "        "
        source = t.get("source", "?")
        color = {"planner": "cyan", "reflection": "magenta"}.get(source, "white")
        self.write(f"[dim]── {ts_s}[/dim] [bold {color}]{source}[/bold {color}] ──")
        self.write(t.get("text", ""))
        self.write("")

    def action_scroll_down_half(self) -> None:
        self.scroll_relative(y=max(1, self.size.height // 2))

    def action_scroll_up_half(self) -> None:
        self.scroll_relative(y=-max(1, self.size.height // 2))


class ThinkingScreen(Screen):
    CSS = """
    ThinkingScreen { layout: vertical; }
    ThinkingPane { height: 1fr; }
    """

    def __init__(self, state: AppState) -> None:
        super().__init__()
        self._state = state

    def compose(self) -> ComposeResult:
        yield StatusHeader(self._state, id="header")
        yield ThinkingPane(self._state)

    def on_mount(self) -> None:
        self.query_one(StatusHeader).set_active("thinking")
