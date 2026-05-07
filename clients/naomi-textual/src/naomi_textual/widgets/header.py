"""Status header showing tab strip + mode/arousal/context_pressure."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widget import Widget
from textual.widgets import Static

from ..state import AppState


class StatusHeader(Widget):
    """Top bar: app title + tab indicators + neuromod status."""

    DEFAULT_CSS = """
    StatusHeader {
        height: 1;
        background: $boost;
    }
    StatusHeader > Horizontal {
        height: 1;
    }
    StatusHeader .title {
        width: auto;
        padding: 0 1;
        color: $accent;
        text-style: bold;
    }
    StatusHeader .tabs {
        width: auto;
        padding: 0 1;
    }
    StatusHeader .spacer {
        width: 1fr;
    }
    StatusHeader .status {
        width: auto;
        padding: 0 1;
    }
    """

    def __init__(self, state: AppState, **kwargs) -> None:
        super().__init__(**kwargs)
        self._state = state
        self._active = "main"

    def compose(self) -> ComposeResult:
        with Horizontal():
            yield Static("naomi-textual", classes="title")
            yield Static(self._tab_str(), classes="tabs", id="tabs")
            yield Static("", classes="spacer")
            yield Static(self._status_str(), classes="status", id="status")

    def on_mount(self) -> None:
        self._state.subscribe(self._on_event)
        self.set_interval(1.0, self._refresh_status)

    def _on_event(self, ev: dict) -> None:
        if ev.get("type") == "NeuromodSnapshot":
            self._refresh_status()

    def set_active(self, name: str) -> None:
        self._active = name
        try:
            self.query_one("#tabs", Static).update(self._tab_str())
        except Exception:  # noqa: BLE001
            pass

    def _tab_str(self) -> str:
        names = [("main", "1 Main"), ("debug", "2 Debug"), ("thinking", "3 Thinking")]
        parts = []
        for key, label in names:
            if key == self._active:
                parts.append(f"[reverse] {label} [/reverse]")
            else:
                parts.append(f" {label} ")
        return " ".join(parts)

    def _refresh_status(self) -> None:
        try:
            self.query_one("#status", Static).update(self._status_str())
        except Exception:  # noqa: BLE001
            pass

    def _status_str(self) -> str:
        n = self._state.neuromod
        mode_color = {
            "wake": "green",
            "nap": "yellow",
            "sleep": "blue",
        }.get(n.mode, "white")
        return (
            f"mode=[{mode_color}]{n.mode}[/{mode_color}] "
            f"arousal={n.arousal:+.2f} "
            f"ctx_pressure={n.context_pressure:.2f}"
        )
