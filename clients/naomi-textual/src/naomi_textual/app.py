"""Naomi Textual TUI application entrypoint."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from textual.app import App
from textual.binding import Binding

from .ipc import NaomiIpcClient
from .screens.debug_screen import DebugScreen
from .screens.main_screen import MainScreen
from .screens.sleep_screen import SleepScreen
from .screens.thinking_screen import ThinkingScreen
from .state import AppState

log = logging.getLogger(__name__)


class NaomiTextualApp(App):
    """Top-level app. Holds shared state + IPC client; owns the SSE worker."""

    CSS = """
    Screen { background: $surface; }
    """

    # Priority bindings fire even when a child widget (e.g. Input) would
    # otherwise consume the key. Without priority, the Input on the main
    # screen would swallow "1"/"2"/"3" as text input.
    BINDINGS = [
        Binding("escape", "goto_main", "main", show=False, priority=True),
        Binding("ctrl+1", "goto_main", "main", show=True, priority=True),
        Binding("ctrl+2", "goto_debug", "debug", show=True, priority=True),
        Binding("ctrl+3", "goto_thinking", "thinking", show=True, priority=True),
        Binding("ctrl+4", "goto_sleep", "sleep", show=True, priority=True),
        Binding("f1", "goto_main", "main", show=True, priority=True),
        Binding("f2", "goto_debug", "debug", show=True, priority=True),
        Binding("f3", "goto_thinking", "thinking", show=True, priority=True),
        Binding("f4", "goto_sleep", "sleep", show=True, priority=True),
        # Ctrl-N cycles forward through all three tabs; Ctrl-Shift-N
        # walks backward. Replaces the prior Ctrl-T jump-to-thinking
        # since cycle now reaches Thinking on its own.
        Binding("ctrl+n", "cycle_tab", "cycle tab", show=True, priority=True),
        Binding("ctrl+shift+n", "cycle_tab_back", "cycle back", show=False, priority=True),
        Binding("ctrl+c", "quit", "quit", show=True, priority=True),
        # These trigger when the focused widget doesn't consume the key
        # (i.e. when Input is not focused — Debug/Thinking screens).
        Binding("tab", "cycle_tab", "cycle", show=False),
        Binding("1", "goto_main", "main", show=False),
        Binding("2", "goto_debug", "debug", show=False),
        Binding("3", "goto_thinking", "thinking", show=False),
        Binding("4", "goto_sleep", "sleep", show=False),
    ]

    def __init__(
        self,
        *,
        socket_path: Path,
        goals_path: Path,
        theme: str = "solarized-light",
    ) -> None:
        super().__init__()
        self._socket_path = socket_path
        self._goals_path = goals_path
        self._initial_theme = theme
        self.state = AppState()
        self.ipc = NaomiIpcClient(socket_path)
        self._stream_task: asyncio.Task | None = None

    async def on_mount(self) -> None:
        # Set the theme before screens compose so panes pick up the
        # palette on first paint. `ansi-*` themes defer color choices
        # to the user's terminal; named themes (solarized-*, dracula,
        # etc.) ship their own palette.
        try:
            self.theme = self._initial_theme
        except Exception:  # noqa: BLE001 — bad theme names just stay on default
            log.warning("unknown theme %r; staying on default", self._initial_theme)
        # Install screens by name so we can switch with push/pop.
        self.install_screen(MainScreen(self.state, self.ipc, self._goals_path), name="main")
        self.install_screen(DebugScreen(self.state), name="debug")
        self.install_screen(ThinkingScreen(self.state), name="thinking")
        self.install_screen(SleepScreen(self.state), name="sleep")
        await self.push_screen("main")
        # Auto-switch to the sleep screen when the daemon enters sleep
        # mode, and back to main when it leaves. Keeps the user on the
        # right view through the long offline phases without needing to
        # press Ctrl-4 themselves.
        self._last_mode = self.state.neuromod.mode
        self.state.subscribe(self._on_event)
        # Start the SSE pump.
        self._stream_task = asyncio.create_task(self._pump())

    def _on_event(self, ev: dict) -> None:
        """Auto-route screens off mode changes."""
        if ev.get("type") != "NeuromodSnapshot":
            return
        new_mode = self.state.neuromod.mode
        if new_mode == self._last_mode:
            return
        prev = self._last_mode
        self._last_mode = new_mode
        if new_mode == "sleep":
            # Remember where we were so we can return on wake.
            cur = self._screen_to_tab(self.screen)
            if cur != "sleep":
                self._pre_sleep_tab = cur
            self.call_later(self._switch_to, "sleep")
        elif prev == "sleep" and new_mode != "sleep":
            target = getattr(self, "_pre_sleep_tab", "main")
            self.call_later(self._switch_to, target)

    async def on_unmount(self) -> None:
        if self._stream_task is not None:
            self._stream_task.cancel()
            try:
                await self._stream_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        await self.ipc.aclose()

    # Number of historical events to request from the daemon's `/events`
    # backfill on every (re)connect. Sized to comfortably cover an
    # active session's chat + executor activity; AppState dedupes by
    # event_id so overlap with already-seen events is harmless.
    BACKFILL_EVENTS = 1000

    async def _pump(self) -> None:
        """Forever-loop: stream events from the daemon into shared state."""
        try:
            async for ev in self.ipc.stream_events(
                reconnect=True, backfill=self.BACKFILL_EVENTS
            ):
                self.state.ingest(ev)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("event pump crashed")

    # ------------------------------------------------------------- actions

    # Cycle order: Main -> Debug -> Thinking -> Main
    _TAB_ORDER = ("main", "debug", "thinking")

    @staticmethod
    def _screen_to_tab(screen: object) -> str:
        name = type(screen).__name__ if screen else ""
        return {
            "MainScreen": "main",
            "DebugScreen": "debug",
            "ThinkingScreen": "thinking",
            "SleepScreen": "sleep",
        }.get(name, "main")

    async def action_cycle_tab(self) -> None:
        cur = self._screen_to_tab(self.screen)
        idx = self._TAB_ORDER.index(cur) if cur in self._TAB_ORDER else 0
        target = self._TAB_ORDER[(idx + 1) % len(self._TAB_ORDER)]
        await self._switch_to(target)

    async def action_cycle_tab_back(self) -> None:
        cur = self._screen_to_tab(self.screen)
        idx = self._TAB_ORDER.index(cur) if cur in self._TAB_ORDER else 0
        target = self._TAB_ORDER[(idx - 1) % len(self._TAB_ORDER)]
        await self._switch_to(target)

    async def action_goto_main(self) -> None:
        await self._switch_to("main")

    async def action_goto_debug(self) -> None:
        await self._switch_to("debug")

    async def action_goto_thinking(self) -> None:
        await self._switch_to("thinking")

    async def action_goto_sleep(self) -> None:
        await self._switch_to("sleep")

    async def _switch_to(self, name: str) -> None:
        target_cls = {
            "main": "MainScreen",
            "debug": "DebugScreen",
            "thinking": "ThinkingScreen",
            "sleep": "SleepScreen",
        }.get(name)
        if self.screen and type(self.screen).__name__ == target_cls:
            return
        # switch_screen handles teardown of the previously-mounted screen.
        await self.switch_screen(name)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="naomi-textual")
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path("./naomi-data"),
        help="Naomi data directory (default ./naomi-data)",
    )
    p.add_argument(
        "--socket",
        type=Path,
        default=None,
        help="Override path to naomid.sock (default <data-dir>/naomid.sock)",
    )
    p.add_argument(
        "--theme",
        default="solarized-light",
        help=(
            "Color theme. `ansi-light` / `ansi-dark` defer to your terminal's "
            "palette; named themes (solarized-light, solarized-dark, dracula, "
            "gruvbox, nord, tokyo-night, catppuccin-*, rose-pine*, monokai, "
            "atom-one-*, flexoki, textual-light, textual-dark) ship their own."
        ),
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    data_dir: Path = args.data_dir
    socket_path: Path = args.socket if args.socket else data_dir / "naomid.sock"
    goals_path = data_dir / "prompts" / "goals.txt"

    if not socket_path.exists():
        print(
            f"naomi-textual: socket {socket_path} does not exist. "
            f"Is the daemon running?",
            file=sys.stderr,
        )
        # Don't exit — the user might want to start the daemon momentarily;
        # the IPC client retries with backoff. But warn loudly.
    app = NaomiTextualApp(
        socket_path=socket_path,
        goals_path=goals_path,
        theme=args.theme,
    )
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
