# naomi-personality-seed

A standalone, one-shot helper that synthesizes Naomi's first-boot
personality and writes it to `<data-dir>/prompts/personality.txt` —
the file the orchestrator loads on top of the compiled-in default (see
`agent/src/prompts.rs`).

The personality is seeded from Naomi's *natal chart*: planet positions
computed for the exact moment Naomi first boots, at her user's
location. The chart is rendered as plain text and read by the planner,
which writes a personality prose block in second person.

This is not fortune-telling. The chart is input data; the planner is
the author. The point is to give each Naomi instance a starting
character that did not come from a questionnaire and is not generic —
something specific to land on, then drift from as she edits her own
personality file over her lifetime.

## Install

```bash
cd services/personality-seed
python -m venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
# or: pip install -e ".[dev]"
```

## Quick start

```bash
naomi-seed-personality \
    --lat 37.7749 \
    --lon -122.4194 \
    --datetime 2026-05-05T14:23:00 \
    --tz America/Los_Angeles \
    --data-dir ~/.naomi \
    --planner-url http://127.0.0.1:8000 \
    --planner-model Qwen/Qwen3-14B
```

To see the chart only, without calling the planner or writing any file:

```bash
naomi-seed-personality \
    --lat 37.7749 --lon -122.4194 \
    --datetime 2026-05-05T14:23:00 --tz America/Los_Angeles \
    --data-dir /tmp/x \
    --planner-url http://x --planner-model Qwen/Qwen3-14B \
    --print-chart
```

## Notes

* **`--datetime` is when Naomi first boots, not your birthday.** The
  whole point is that *this* Naomi instance has her own birth moment —
  her temperament is seeded from the world she came into being in, not
  from yours.
* **Refuses to overwrite.** If `<data-dir>/prompts/personality.txt`
  already exists, the run fails with a non-zero exit code unless you
  pass `--force`. Naomi self-edits that file as she comes to know
  herself, and we do not want to blow away that work.
* **House system: whole-sign.** Picked over Placidus because whole-sign
  is well-defined at every latitude (Placidus degenerates near the
  poles) and produces clean integer cusps that read cleanly to the
  planner. Documented in `src/personality_seed/chart.py`.
* **Aspects.** Major aspects only — conjunction, sextile, square,
  trine, opposition — within +/- 6 degrees of orb. One aspect per pair,
  tightest orb first.
* **Ephemeris files.** `pyswisseph` ships with the Moshier built-in
  approximation, accurate to a few arc-seconds for the modern era and
  requiring no external files. Default behavior is `set_ephe_path(None)`
  which selects Moshier. For higher precision, download the Swiss
  Ephemeris data files and pass `--ephe-path /path/to/ephe`.
* **Finding your lat/lon.** Right-click in Google Maps → "What's here?"
  shows decimal degrees. Positive lat = north of equator, positive lon
  = east of Greenwich. San Francisco is roughly `37.77, -122.42`.

## Layout

```
services/personality-seed/
  pyproject.toml
  README.md
  src/personality_seed/
    __init__.py
    cli.py             # entrypoint
    chart.py           # natal chart computation via pyswisseph
    synthesis.py       # planner call + prompt assembly
  prompts/
    personality_synthesis.txt   # system prompt for the planner
  tests/
    test_chart.py
    test_synthesis.py
```

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

`pytest-httpx` mocks the planner endpoint, so no model server is needed
for the test suite. The chart tests pin shape and a couple of known
sign placements (Sun in Capricorn on 2026-01-01) to lock down the
pipeline.

## Future work

* `pyswisseph` install can be fragile on platforms without the standard
  C toolchain. If `pip install pyswisseph` fails, try the prebuilt
  manylinux wheel directly, or build from source with Swiss Ephemeris's
  upstream C files. We do not substitute a different ephemeris library;
  Swiss Ephemeris is the standard.
* Higher-precision ephemeris files via `--ephe-path`. Moshier is good
  to a few arc-seconds for the modern era, which is well below the
  resolution at which it would matter for personality synthesis.
