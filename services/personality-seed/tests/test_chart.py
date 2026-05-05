"""Sanity tests for natal chart computation.

These don't aim for ephemeris-precision; they pin down that the pipeline
runs end-to-end and returns shape-correct, basically-right data for a
fixed reference moment.
"""

from __future__ import annotations

from datetime import datetime, timezone

from personality_seed.chart import (
    PLANETS,
    SIGNS,
    compute_chart,
    render_chart,
)


def _chart():
    # 2026-01-01 00:00 UTC at Greenwich. Naive datetime + tz_name=UTC.
    return compute_chart(
        local_datetime=datetime(2026, 1, 1, 0, 0, 0),
        tz_name="UTC",
        lat=51.4769,
        lon=0.0,
    )


def test_sun_in_capricorn_on_new_year():
    chart = _chart()
    sun = next(p for p in chart.planets if p.name == "Sun")
    # Tropical Sun is in Capricorn from ~Dec 22 through ~Jan 19.
    assert sun.sign == "Capricorn", f"expected Capricorn, got {sun.sign}"
    assert 0.0 <= sun.sign_degree < 30.0


def test_chart_has_all_expected_planets():
    chart = _chart()
    names_found = [p.name for p in chart.planets]
    expected = [name for name, _ in PLANETS]
    assert names_found == expected


def test_houses_are_in_range():
    chart = _chart()
    for p in chart.planets:
        assert 1 <= p.house <= 12, f"{p.name} in house {p.house}"


def test_rising_sign_is_a_real_sign():
    chart = _chart()
    assert chart.rising_sign in SIGNS
    assert chart.midheaven_sign in SIGNS


def test_aspects_have_orb_within_six_degrees():
    chart = _chart()
    # At any given moment some major aspects exist among the ten classical
    # planets within +/- 6 degrees. We don't pin specific pairs (the
    # ephemeris will drift), only that the list is non-empty and shape-
    # correct.
    assert len(chart.aspects) > 0
    for asp in chart.aspects:
        assert asp.orb <= 6.0
        assert asp.name in {"conjunction", "sextile", "square", "trine", "opposition"}


def test_render_chart_includes_expected_sections():
    chart = _chart()
    text = render_chart(chart)
    assert "Rising (Ascendant):" in text
    assert "Midheaven:" in text
    assert "Planets:" in text
    assert "Sun in" in text
    # Aspects header only present when there are aspects (there will be).
    assert "Aspects" in text


def test_utc_moment_round_trips():
    chart = _chart()
    # We passed a UTC-naive datetime + tz_name UTC; the stored UTC moment
    # should match exactly.
    assert chart.moment_utc == datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)


def test_tz_aware_input_is_respected():
    """Passing an already-tz-aware datetime should ignore tz_name."""
    from zoneinfo import ZoneInfo

    aware = datetime(2026, 1, 1, 4, 0, 0, tzinfo=ZoneInfo("America/New_York"))
    chart = compute_chart(
        local_datetime=aware,
        tz_name="UTC",  # ignored because aware is already tz-aware
        lat=40.7,
        lon=-74.0,
    )
    # 2026-01-01 04:00 EST = 2026-01-01 09:00 UTC
    assert chart.moment_utc == datetime(2026, 1, 1, 9, 0, 0, tzinfo=timezone.utc)
