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
        # Fingerprint of pending/failed flags on lines rendered so far.
        # Lets us detect in-place transitions (pending → confirmed, or
        # pending → failed) and trigger a clear+replay.
        self._flags: tuple[tuple[bool, bool], ...] = ()
        self.border_title = "chat"

    def on_mount(self) -> None:
        # Replay any chat we already have.
        self._full_redraw()
        self._state.subscribe(self._on_event)

    def _on_event(self, ev: dict) -> None:
        chat = self._state.chat
        n = len(chat)
        flags = tuple((line.pending, line.failed) for line in chat)
        # Any flag mutation on already-rendered lines forces a clear
        # + replay since RichLog is append-only.
        if n == self._seen and flags == self._flags:
            return
        if (
            n >= self._seen
            and flags[: self._seen] == self._flags
        ):
            # Pure append — render only the new tail.
            new_lines = list(chat)[self._seen :]
            for line in new_lines:
                self._render_chat(line)
            self._seen = n
            self._flags = flags
            return
        # In-place state changed (pending → confirmed/failed). Redraw.
        self._full_redraw()

    def _full_redraw(self) -> None:
        self.clear()
        chat = self._state.chat
        for line in chat:
            self._render_chat(line)
        self._seen = len(chat)
        self._flags = tuple((line.pending, line.failed) for line in chat)

    def _render_chat(self, line: ChatLine) -> None:
        ts = line.ts.strftime("%H:%M:%S") if line.ts else "        "
        if line.who == "user":
            if line.failed:
                marker = "[red]✗[/red]"
                self.write(
                    f"[dim]{ts}[/dim] [bold cyan]you[/bold cyan]  "
                    f"{marker} [red]{line.text}[/red] [dim](send failed)[/dim]"
                )
            elif line.pending:
                self.write(
                    f"[dim]{ts}[/dim] [bold cyan]you[/bold cyan]  "
                    f"[dim]{line.text} …[/dim]"
                )
            else:
                self.write(f"[dim]{ts}[/dim] [bold cyan]you[/bold cyan]  {line.text}")
        else:
            self.write(f"[dim]{ts}[/dim] [bold green]naomi[/bold green] {line.text}")

    # Half-page scroll helpers — Textual's RichLog doesn't ship them.
    def action_scroll_down_half(self) -> None:
        self.scroll_relative(y=max(1, self.size.height // 2))

    def action_scroll_up_half(self) -> None:
        self.scroll_relative(y=-max(1, self.size.height // 2))
