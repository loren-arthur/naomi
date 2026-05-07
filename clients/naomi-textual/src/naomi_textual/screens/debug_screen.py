"""Debug screen: 2x2 grid + last-episode panel."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import Screen

from ..state import AppState
from ..widgets.debug_panes import (
    AmygdalaPane,
    ExecutorLogPane,
    LastEpisodePane,
    NeuromodPane,
    PlanPane,
)
from ..widgets.header import StatusHeader


class DebugScreen(Screen):
    CSS = """
    DebugScreen { layout: vertical; }
    #grid { height: 2fr; }
    #row1, #row2 { height: 1fr; }
    #grid > Vertical > Horizontal > * { width: 1fr; }
    #last { height: 1fr; }
    """

    def __init__(self, state: AppState) -> None:
        super().__init__()
        self._state = state

    def compose(self) -> ComposeResult:
        yield StatusHeader(self._state, id="header")
        with Vertical(id="grid"):
            with Horizontal(id="row1"):
                yield NeuromodPane(self._state)
                yield PlanPane(self._state)
            with Horizontal(id="row2"):
                yield ExecutorLogPane(self._state)
                yield AmygdalaPane(self._state)
        yield LastEpisodePane(self._state, id="last")

    def on_mount(self) -> None:
        self.query_one(StatusHeader).set_active("debug")
