"""Naomi first-boot personality seeder CLI."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import typer
from dateutil.parser import isoparse

from .chart import compute_chart, render_chart
from .synthesis import SynthesisError, synthesize_personality

def _parse_local_dt(s: str) -> datetime:
    """Accept 'YYYY-MM-DDTHH:MM:SS' or any ISO-8601-ish string."""
    return isoparse(s)


def seed(
    lat: float = typer.Option(..., "--lat", help="Location latitude in decimal degrees."),
    lon: float = typer.Option(..., "--lon", help="Location longitude in decimal degrees."),
    datetime_: str = typer.Option(
        ...,
        "--datetime",
        help="Naomi's birth moment (first-boot time), local clock, ISO-8601 e.g. 2026-05-05T14:23:00",
    ),
    tz: str = typer.Option(
        ...,
        "--tz",
        help="IANA timezone name for the datetime, e.g. America/Los_Angeles.",
    ),
    data_dir: Path = typer.Option(
        ...,
        "--data-dir",
        help="Naomi data dir. Personality is written to <data-dir>/prompts/personality.txt.",
    ),
    planner_url: str = typer.Option(
        ...,
        "--planner-url",
        help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8000",
    ),
    planner_model: str = typer.Option(
        ..., "--planner-model", help="Model id, e.g. Qwen/Qwen3-14B"
    ),
    planner_bearer: Optional[str] = typer.Option(
        None, "--planner-bearer", help="Optional bearer token for the planner endpoint."
    ),
    force: bool = typer.Option(
        False, "--force", help="Overwrite an existing personality.txt."
    ),
    print_chart: bool = typer.Option(
        False,
        "--print-chart",
        help="Print the rendered chart and exit. Does not call the planner or write any file.",
    ),
    ephe_path: Optional[Path] = typer.Option(
        None,
        "--ephe-path",
        help="Optional Swiss Ephemeris data directory. Default: Moshier built-in (no files needed).",
    ),
) -> None:
    """Compute the chart, call the planner, write personality.txt."""
    try:
        local_dt = _parse_local_dt(datetime_)
    except (ValueError, TypeError) as e:
        typer.secho(f"could not parse --datetime: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)

    chart = compute_chart(
        local_datetime=local_dt,
        tz_name=tz,
        lat=lat,
        lon=lon,
        ephe_path=str(ephe_path) if ephe_path is not None else None,
    )
    chart_text = render_chart(chart)

    if print_chart:
        typer.echo(chart_text, nl=False)
        raise typer.Exit(code=0)

    target_dir = data_dir / "prompts"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / "personality.txt"

    if target.exists() and not force:
        typer.secho(
            f"refusing to overwrite existing personality at {target} (pass --force to overwrite)",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        result = synthesize_personality(
            chart_text=chart_text,
            planner_url=planner_url,
            planner_model=planner_model,
            bearer=planner_bearer,
        )
    except SynthesisError as e:
        typer.secho(f"synthesis failed: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=3)

    target.write_text(result.text + "\n", encoding="utf-8")

    preview = result.text.splitlines()[0] if result.text else ""
    typer.echo(f"wrote {target}")
    typer.echo(f"preview: {preview[:120]}")


def main() -> None:
    """Entrypoint registered as `naomi-seed-personality`.

    Single-command Typer app: we pass `seed` directly to ``typer.run`` so
    the user invokes ``naomi-seed-personality --lat ...`` rather than
    ``naomi-seed-personality seed --lat ...``.
    """
    typer.run(seed)


if __name__ == "__main__":
    main()
