"""Natal-chart computation via Swiss Ephemeris (pyswisseph).

We compute:

* Tropical longitudes of Sun, Moon, Mercury, Venus, Mars, Jupiter, Saturn,
  Uranus, Neptune, Pluto.
* Ascendant (Rising) and Midheaven (MC).
* Whole-sign houses for each planet. Whole-sign was picked over Placidus
  for two reasons: (a) it is well-defined at every latitude (Placidus
  fails near the poles), and (b) it gives clean, integer house cusps
  that the LLM can read without rounding noise. The rising sign defines
  house 1; subsequent signs in zodiac order are houses 2..12.
* Major aspects between the ten planets within +/- 6 degrees of orb:
  conjunction (0), sextile (60), square (90), trine (120), opposition
  (180).

Ephemeris files: pyswisseph ships with the Moshier built-in fallback.
``swe.set_ephe_path(None)`` (the default) selects Moshier, which is
accurate to within a few arc-seconds for the modern era and requires
no external files. For higher precision the user can drop the standard
Swiss Ephemeris files in a directory and pass ``ephe_path``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
from zoneinfo import ZoneInfo

import swisseph as swe

SIGNS = [
    "Aries",
    "Taurus",
    "Gemini",
    "Cancer",
    "Leo",
    "Virgo",
    "Libra",
    "Scorpio",
    "Sagittarius",
    "Capricorn",
    "Aquarius",
    "Pisces",
]

# (name, swe constant). Order matters: it's the order the chart prints in.
PLANETS: list[tuple[str, int]] = [
    ("Sun", swe.SUN),
    ("Moon", swe.MOON),
    ("Mercury", swe.MERCURY),
    ("Venus", swe.VENUS),
    ("Mars", swe.MARS),
    ("Jupiter", swe.JUPITER),
    ("Saturn", swe.SATURN),
    ("Uranus", swe.URANUS),
    ("Neptune", swe.NEPTUNE),
    ("Pluto", swe.PLUTO),
]

# Major aspects: name, exact angle.
ASPECTS: list[tuple[str, float]] = [
    ("conjunction", 0.0),
    ("sextile", 60.0),
    ("square", 90.0),
    ("trine", 120.0),
    ("opposition", 180.0),
]

DEFAULT_ORB_DEG = 6.0


@dataclass
class PlanetPlacement:
    name: str
    longitude: float  # 0..360
    sign: str
    sign_degree: float  # 0..30 within the sign
    house: int  # 1..12


@dataclass
class AspectHit:
    a: str
    b: str
    name: str
    orb: float  # absolute degrees off-exact


@dataclass
class NatalChart:
    moment_utc: datetime
    lat: float
    lon: float
    ascendant_longitude: float
    midheaven_longitude: float
    rising_sign: str
    midheaven_sign: str
    planets: list[PlanetPlacement] = field(default_factory=list)
    aspects: list[AspectHit] = field(default_factory=list)


def _sign_for(longitude: float) -> tuple[str, float]:
    lon = longitude % 360.0
    idx = int(lon // 30.0)
    return SIGNS[idx], lon - idx * 30.0


def _whole_sign_house(planet_lon: float, ascendant_lon: float) -> int:
    """Whole-sign house: house 1 covers the rising sign in full."""
    rising_idx = int(ascendant_lon % 360.0 // 30.0)
    planet_idx = int(planet_lon % 360.0 // 30.0)
    # Houses 1..12 = signs at offsets 0..11 from the rising sign.
    return ((planet_idx - rising_idx) % 12) + 1


def _to_julian_day_utc(local_dt_naive: datetime, tz_name: str) -> tuple[float, datetime]:
    """Localize a naive local datetime, convert to UT, return (jd_ut, utc_dt)."""
    if local_dt_naive.tzinfo is not None:
        utc_dt = local_dt_naive.astimezone(timezone.utc)
    else:
        utc_dt = local_dt_naive.replace(tzinfo=ZoneInfo(tz_name)).astimezone(timezone.utc)
    hour = utc_dt.hour + utc_dt.minute / 60.0 + (utc_dt.second + utc_dt.microsecond / 1e6) / 3600.0
    jd = swe.julday(utc_dt.year, utc_dt.month, utc_dt.day, hour)
    return jd, utc_dt


def compute_chart(
    *,
    local_datetime: datetime,
    tz_name: str,
    lat: float,
    lon: float,
    ephe_path: Optional[str] = None,
    orb_deg: float = DEFAULT_ORB_DEG,
) -> NatalChart:
    """Compute a natal chart.

    Parameters
    ----------
    local_datetime
        Naomi's birth moment in the user's local clock. May be naive
        (interpreted as ``tz_name``) or tz-aware.
    tz_name
        IANA timezone, e.g. ``"America/Los_Angeles"``. Used only when
        ``local_datetime`` is naive.
    lat, lon
        Decimal degrees. Positive lat = north, positive lon = east.
    ephe_path
        Optional path to Swiss Ephemeris data files. ``None`` uses the
        Moshier built-in approximation (no files needed).
    orb_deg
        Maximum orb (in degrees) for major aspects.
    """
    if ephe_path is not None:
        swe.set_ephe_path(ephe_path)
    else:
        # Moshier built-in: no external files required.
        swe.set_ephe_path(None)

    jd_ut, utc_dt = _to_julian_day_utc(local_datetime, tz_name)

    # Houses + ASC/MC. Hsys 'W' = whole-sign. swe returns ASC at index 0
    # and MC at index 1 of the second tuple regardless of house system.
    cusps, ascmc = swe.houses(jd_ut, lat, lon, b"W")
    ascendant = ascmc[0] % 360.0
    midheaven = ascmc[1] % 360.0
    rising_sign, _ = _sign_for(ascendant)
    mc_sign, _ = _sign_for(midheaven)

    # Use SWIEPH for body calcs (it falls back to Moshier when ephe files
    # are absent because we set_ephe_path(None) above).
    flag = swe.FLG_SWIEPH | swe.FLG_SPEED

    placements: list[PlanetPlacement] = []
    for name, body in PLANETS:
        pos, _ret = swe.calc_ut(jd_ut, body, flag)
        lon_deg = pos[0] % 360.0
        sign, sd = _sign_for(lon_deg)
        house = _whole_sign_house(lon_deg, ascendant)
        placements.append(
            PlanetPlacement(
                name=name,
                longitude=lon_deg,
                sign=sign,
                sign_degree=sd,
                house=house,
            )
        )

    aspects = _find_aspects(placements, orb_deg=orb_deg)

    return NatalChart(
        moment_utc=utc_dt,
        lat=lat,
        lon=lon,
        ascendant_longitude=ascendant,
        midheaven_longitude=midheaven,
        rising_sign=rising_sign,
        midheaven_sign=mc_sign,
        planets=placements,
        aspects=aspects,
    )


def _angular_separation(a: float, b: float) -> float:
    """Smallest angular distance in [0, 180]."""
    d = abs((a - b) % 360.0)
    return d if d <= 180.0 else 360.0 - d


def _find_aspects(planets: list[PlanetPlacement], *, orb_deg: float) -> list[AspectHit]:
    hits: list[AspectHit] = []
    for i in range(len(planets)):
        for j in range(i + 1, len(planets)):
            sep = _angular_separation(planets[i].longitude, planets[j].longitude)
            for name, exact in ASPECTS:
                orb = abs(sep - exact)
                if orb <= orb_deg:
                    hits.append(
                        AspectHit(
                            a=planets[i].name,
                            b=planets[j].name,
                            name=name,
                            orb=orb,
                        )
                    )
                    break  # at most one aspect per pair
    # Tightest orbs first — usually the more meaningful aspects.
    hits.sort(key=lambda h: h.orb)
    return hits


def render_chart(chart: NatalChart) -> str:
    """Render a chart as a plain-text block for an LLM to read."""
    lines: list[str] = []
    moment = chart.moment_utc.strftime("%Y-%m-%d %H:%M:%S UTC")
    lines.append(f"Natal chart for moment of first boot: {moment}")
    lines.append(f"Location: lat {chart.lat:.4f}, lon {chart.lon:.4f}")
    lines.append(f"House system: whole-sign")
    lines.append("")
    lines.append(f"Rising (Ascendant): {chart.rising_sign} ({_fmt_deg(chart.ascendant_longitude)})")
    lines.append(f"Midheaven: {chart.midheaven_sign} ({_fmt_deg(chart.midheaven_longitude)})")
    lines.append("")
    lines.append("Planets:")
    for p in chart.planets:
        lines.append(
            f"  {p.name} in {p.sign} (house {p.house}) at {p.sign_degree:.1f} degrees of {p.sign}"
        )
    if chart.aspects:
        lines.append("")
        lines.append("Aspects (orb <= 6 degrees):")
        for asp in chart.aspects:
            lines.append(f"  {asp.a} {asp.name} {asp.b} (orb {asp.orb:.1f} degrees)")
    return "\n".join(lines) + "\n"


def _fmt_deg(longitude: float) -> str:
    """Format a 0..360 longitude as 'Sign DD.D'."""
    sign, sd = _sign_for(longitude)
    return f"{sign} {sd:.1f}"
