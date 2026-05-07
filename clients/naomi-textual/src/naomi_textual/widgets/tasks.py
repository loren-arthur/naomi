"""Executor-tasks widget — shows all tool dispatches, active first."""

from __future__ import annotations

from typing import Any

from textual.binding import Binding
from textual.widgets import RichLog

from ..state import AppState

_STATUS_MARKER = {
    "running": "[bold yellow]…[/bold yellow]",
    "done": "[bold green]✓[/bold green]",
    "error": "[bold red]✗[/bold red]",
}


def _summarize_args(args: Any) -> str:
    if not isinstance(args, dict) or not args:
        return ""
    # Prefer a few human-meaningful keys; fall back to first key.
    for key in ("text", "query", "path", "reason", "name", "id"):
        v = args.get(key)
        if isinstance(v, str) and v:
            s = v.strip().replace("\n", " ")
            return f'{key}="{s if len(s) <= 60 else s[:57] + "…"}"'
    # Generic: show the first scalar key=value.
    for k, v in args.items():
        if isinstance(v, str | int | float | bool):
            sv = str(v).replace("\n", " ")
            return f"{k}={sv if len(sv) <= 60 else sv[:57] + '…'}"
    return ""


def _aggregate_tasks(log: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pair ExecutorCall entries with their ExecutorResult entries.

    Returns a list of merged tasks in chronological order (oldest first).
    Matching: prefer job_id; otherwise next unmatched result with same tool.
    """
    tasks: list[dict[str, Any]] = []
    # Index of unmatched calls awaiting a result. Keys are positions in tasks.
    pending_by_job: dict[str, int] = {}
    pending_by_tool: dict[str, list[int]] = {}

    for entry in log:
        phase = entry.get("phase")
        tool = entry.get("tool") or "?"
        if phase == "call":
            task = {
                "tool": tool,
                "args": entry.get("args"),
                "kind": entry.get("kind"),
                "step_index": entry.get("step_index"),
                "job_id": entry.get("job_id"),
                "ts_call": entry.get("ts"),
                "ts_result": None,
                "output": None,
                "error": None,
                "latency_ms": None,
                "status": "running",
            }
            idx = len(tasks)
            tasks.append(task)
            jid = entry.get("job_id")
            if jid:
                pending_by_job[jid] = idx
            pending_by_tool.setdefault(tool, []).append(idx)
        elif phase == "result":
            jid = entry.get("job_id")
            idx: int | None = None
            if jid and jid in pending_by_job:
                idx = pending_by_job.pop(jid)
                # Also drop from per-tool queue.
                queue = pending_by_tool.get(tool) or []
                if idx in queue:
                    queue.remove(idx)
            else:
                queue = pending_by_tool.get(tool) or []
                if queue:
                    idx = queue.pop(0)
                    pjid = tasks[idx].get("job_id")
                    if pjid and pjid in pending_by_job:
                        pending_by_job.pop(pjid, None)
            if idx is None:
                # Result with no matching call — surface as a standalone task
                # so the user still sees it.
                tasks.append(
                    {
                        "tool": tool,
                        "args": None,
                        "kind": None,
                        "step_index": None,
                        "job_id": jid,
                        "ts_call": None,
                        "ts_result": entry.get("ts"),
                        "output": entry.get("output"),
                        "error": entry.get("error"),
                        "latency_ms": entry.get("latency_ms"),
                        "status": "error" if entry.get("error") else "done",
                    }
                )
            else:
                t = tasks[idx]
                t["ts_result"] = entry.get("ts")
                t["output"] = entry.get("output")
                t["error"] = entry.get("error")
                t["latency_ms"] = entry.get("latency_ms")
                t["status"] = "error" if entry.get("error") else "done"

    return tasks


class TasksPane(RichLog):
    BINDINGS = [
        Binding("j", "scroll_down", "down", show=False),
        Binding("k", "scroll_up", "up", show=False),
    ]

    DEFAULT_CSS = """
    TasksPane {
        border: solid $primary;
        padding: 0 1;
    }
    """

    def __init__(self, state: AppState, **kwargs) -> None:
        super().__init__(wrap=True, markup=True, highlight=False, **kwargs)
        self._state = state
        self.border_title = "executor tasks"

    def on_mount(self) -> None:
        self._render()
        self._state.subscribe(self._on_event)

    def _on_event(self, ev: dict) -> None:
        if ev.get("type") in {"ExecutorCall", "ExecutorResult"}:
            self._render()
            return
        # Async tool completions arrive as Observations on the
        # tool_result channel (the orchestrator emits no ExecutorResult
        # for async tools). The state handler folds these into
        # executor_log; we also need to refresh on them so the running →
        # done flip is visible immediately.
        if ev.get("type") == "Observation":
            data = ev.get("data") or {}
            if data.get("channel") == "tool_result":
                self._render()

    def _format_line(self, t: dict[str, Any]) -> str:
        marker = _STATUS_MARKER.get(t["status"], " ")
        tool = t["tool"]
        kind = t.get("kind")
        kind_tag = f"[magenta]{kind}[/magenta] " if kind == "async" else ""
        line = f"{marker} {kind_tag}[bold]{tool}[/bold]"
        step_idx = t.get("step_index")
        if step_idx is not None:
            line += f" [dim][step {step_idx}][/dim]"
        summary = _summarize_args(t.get("args"))
        if summary:
            line += f" [dim]{summary}[/dim]"
        if t["status"] == "done":
            lat = t.get("latency_ms")
            if lat is not None:
                line += f" [dim]({lat} ms)[/dim]"
        elif t["status"] == "error":
            err = t.get("error")
            if err:
                err_s = str(err).replace("\n", " ")
                if len(err_s) > 60:
                    err_s = err_s[:57] + "…"
                line += f" [red]{err_s}[/red]"
        return line

    def _render(self) -> None:
        self.clear()
        tasks = _aggregate_tasks(list(self._state.executor_log))
        if not tasks:
            self.write("[dim](no executor activity yet)[/dim]")
            return

        active = [t for t in tasks if t["status"] == "running"]
        finished = [t for t in tasks if t["status"] != "running"]
        # Active: oldest-first (running longest is most interesting at top).
        # Finished: newest-first below the divider.
        finished.reverse()

        if active:
            self.write(f"[bold]active ({len(active)})[/bold]")
            for t in active:
                self.write(self._format_line(t))
            if finished:
                self.write("[dim]──────────[/dim]")
        if finished:
            self.write(f"[bold dim]recent ({len(finished)})[/bold dim]")
            for t in finished:
                self.write(self._format_line(t))
