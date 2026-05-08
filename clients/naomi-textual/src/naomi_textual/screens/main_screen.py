"""Main screen: chat | (goal / active tasks), input bar at bottom."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Input

from ..state import AppState
from ..widgets.chat import ChatPane
from ..widgets.goal import GoalPane
from ..widgets.header import StatusHeader
from ..widgets.tasks import TasksPane

if TYPE_CHECKING:
    from ..ipc import NaomiIpcClient


class MainScreen(Screen):
    # Priority bindings that fire even when Input has focus. Without
    # these, the Ctrl-D / Ctrl-U / PgUp / PgDn keys never reach the
    # ChatPane on the default-focus Main screen.
    BINDINGS = [
        Binding("ctrl+d", "chat_page_down", "page down", show=False, priority=True),
        Binding("ctrl+u", "chat_page_up", "page up", show=False, priority=True),
        Binding("pageup", "chat_page_up", "page up", show=False, priority=True),
        Binding("pagedown", "chat_page_down", "page down", show=False, priority=True),
    ]

    CSS = """
    MainScreen {
        layout: vertical;
    }
    #body {
        height: 1fr;
    }
    #left {
        width: 7fr;
    }
    #right {
        width: 3fr;
    }
    #input {
        height: 3;
        border: solid $accent;
    }
    GoalPane { height: auto; min-height: 5; max-height: 12; }
    TasksPane { height: 1fr; }
    """

    def __init__(self, state: AppState, ipc: "NaomiIpcClient", goals_path: Path) -> None:
        super().__init__()
        self._state = state
        self._ipc = ipc
        self._goals_path = goals_path

    def compose(self) -> ComposeResult:
        yield StatusHeader(self._state, id="header")
        with Horizontal(id="body"):
            yield ChatPane(self._state, id="left")
            with Vertical(id="right"):
                yield GoalPane(self._goals_path, id="goal")
                yield TasksPane(self._state, id="tasks")
        yield Input(placeholder="type and press Enter to send to naomi…", id="input")

    def on_mount(self) -> None:
        self.query_one(StatusHeader).set_active("main")
        self.query_one(Input).focus()

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        if not text:
            return
        # Optimistic render: show the line immediately as pending so the
        # user gets instant feedback. The daemon's Observation echo will
        # later flip it to confirmed (see state._handle_observation).
        inp = self.query_one(Input)
        inp.value = ""
        line = self._state.add_optimistic_user_chat(text)
        try:
            ok = await self._ipc.submit_input(text)
        except Exception:  # noqa: BLE001 — surface as a failed line, not a crash
            ok = False
        if not ok:
            self._state.mark_optimistic_failed(line)
            self.app.bell()

    # Screen-level scroll actions: route page-up/page-down to the chat
    # pane regardless of which widget currently has focus, so the user
    # can browse history while still typing.
    def action_chat_page_down(self) -> None:
        chat = self.query_one(ChatPane)
        chat.scroll_relative(y=max(1, chat.size.height // 2))

    def action_chat_page_up(self) -> None:
        chat = self.query_one(ChatPane)
        chat.scroll_relative(y=-max(1, chat.size.height // 2))
