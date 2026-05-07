"""Current-goal widget — polls `data_dir/prompts/goals.txt` on a 1s timer."""

from __future__ import annotations

from pathlib import Path

from textual.widgets import Static


class GoalPane(Static):
    DEFAULT_CSS = """
    GoalPane {
        border: solid $primary;
        padding: 0 1;
        height: auto;
        min-height: 5;
    }
    """

    def __init__(self, goals_path: Path, **kwargs) -> None:
        super().__init__("(loading goals…)", **kwargs)
        self._path = goals_path
        self._last_text: str | None = None
        self.border_title = "goal"

    def on_mount(self) -> None:
        self._refresh()
        self.set_interval(1.0, self._refresh)

    def _refresh(self) -> None:
        try:
            text = self._path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            text = "(no goals.txt found)"
        except OSError as e:
            text = f"(error reading goals.txt: {e})"
        if not text:
            text = "(no goal set)"
        if text != self._last_text:
            self._last_text = text
            self.update(text)
