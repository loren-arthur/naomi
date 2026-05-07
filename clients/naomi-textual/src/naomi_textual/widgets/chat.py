"""Chat scrollback widget."""

from __future__ import annotations

from textual.binding import Binding
from textual.widgets import RichLog

from ..state import AppState, ChatLine


class ChatPane(RichLog):
    """Scrollable chat log. user lines blue, naomi lines green."""

    BINDINGS = [
        Binding("j", "scroll_down", "down", show=False),
        Binding("k", "scroll_up", "up", show=False),
        Binding("ctrl+d", "scroll_down_half", "page down", show=False),
        Binding("ctrl+u", "scroll_up_half", "page up", show=False),
        Binding("g,g", "scroll_home", "top", show=False),
        Binding("shift+g", "scroll_end", "bottom", show=False),
    ]

    DEFAULT_CSS = """
    ChatPane {
        border: solid $primary;
        padding: 0 1;
    }
    """

    def __init__(self, state: AppState, **kwargs) -> None:
        super().__init__(wrap=True, markup=True, highlight=False, **kwargs)
        self._state = state
        self._seen = 0
        self.border_title = "chat"

    def on_mount(self) -> None:
        # Replay any chat we already have.
        for line in self._state.chat:
            self._render_chat(line)
        self._seen = len(self._state.chat)
        self._state.subscribe(self._on_event)

    def _on_event(self, ev: dict) -> None:
        # Re-emit any chat lines added since the last tick.
        n = len(self._state.chat)
        if n <= self._seen:
            return
        new_lines = list(self._state.chat)[self._seen :]
        self._seen = n
        for line in new_lines:
            self._render_chat(line)

    def _render_chat(self, line: ChatLine) -> None:
        ts = line.ts.strftime("%H:%M:%S") if line.ts else "        "
        if line.who == "user":
            self.write(f"[dim]{ts}[/dim] [bold cyan]you[/bold cyan]  {line.text}")
        else:
            self.write(f"[dim]{ts}[/dim] [bold green]naomi[/bold green] {line.text}")

    # Half-page scroll helpers — Textual's RichLog doesn't ship them.
    def action_scroll_down_half(self) -> None:
        self.scroll_relative(y=max(1, self.size.height // 2))

    def action_scroll_up_half(self) -> None:
        self.scroll_relative(y=-max(1, self.size.height // 2))
