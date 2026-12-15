"""Fetch weather data for upcoming Bundesliga fixtures.

Uses the Open-Meteo API (free, no API key required).
For each upcoming fixture, looks up the stadium coordinates and fetches
the forecast for that match date.

Outputs:
    data_files/raw/match_weather.csv

Usage:
    python fetch_weather_data.py

Called by: automation/nightly_pipeline.py
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

# ── Stadium Coordinates ────────────────────────────────────────────────────
# (latitude, longitude) for each Bundesliga club's home stadium
STADIUM_COORDS: dict[str, tuple[float, float]] = {
    "Bayern Munich":  (48.2188,  11.6247),   # Allianz Arena
    "Dortmund":       (51.4926,   7.4518),   # Signal Iduna Park
    "Leverkusen":     (51.0383,   7.0023),   # BayArena
    "RB Leipzig":     (51.3455,  12.3484),   # Red Bull Arena
    "Ein Frankfurt":  (50.0687,   8.6454),   # Deutsche Bank Park
    "Wolfsburg":      (52.4327,  10.8027),   # Volkswagen Arena
    "M'gladbach":     (51.1743,   6.3852),   # Borussia-Park
    "Hoffenheim":     (49.2384,   8.8883),   # PreZero Arena
    "Freiburg":       (47.9875,   7.8943),   # Europa-Park Stadion
    "Union Berlin":   (52.4573,  13.5672),   # An der Alten Försterei
    "Stuttgart":      (48.7924,   9.2320),   # MHPArena
    "Augsburg":       (48.3237,  10.8864),   # WWK Arena
    "Mainz":          (49.9845,   8.2249),   # Mewa Arena
    "Werder Bremen":  (53.0664,   8.8377),   # Wohninvest Weserstadion
    "FC Koln":        (50.9333,   6.8750),   # RheinEnergieStadion
    "Hertha":         (52.5145,  13.2394),   # Olympiastadion Berlin
    "Hamburg":        (53.5872,   9.8980),   # Volksparkstadion
    "Schalke 04":     (51.5541,   7.0677),   # Veltins-Arena
    "Bochum":         (51.4906,   7.2148),   # Vonovia Ruhrstadion
    "Heidenheim":     (48.6764,  10.1469),   # Voith-Arena
    "Darmstadt":      (49.8640,   8.6490),   # Merck-Stadion
    "St Pauli":       (53.5560,   9.9682),   # Millerntor-Stadion
    "Holstein Kiel":  (54.3384,  10.1318),   # Holstein-Stadion
    "Greuther Furth": (49.4766,  10.9897),   # Sportpark Ronhof
    "Ingolstadt":     (48.7744,  11.4333),   # Audi Sportpark
    # 2026-27 promoted clubs
    "Elversberg":     (49.3188,   7.1216),   # URSAPHARM-Arena an der Kaiserlinde
    "Paderborn":      (51.7160,   8.7148),   # Home Deluxe Arena
}

# ── Helpers ────────────────────────────────────────────────────────────────

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
# Open-Meteo renamed `weathercode` → `weather_code` and `windspeed_10m_max` →
# `wind_speed_10m_max`; the old names now 400 upstream.
DAILY_PARAMS  = "temperature_2m_max,precipitation_sum,wind_speed_10m_max,weather_code"
HOURLY_PARAMS = "relative_humidity_2m"

# Open-Meteo forecasts reach ~16 days ahead; skip later dates instead of
# letting the API 400. Those rows self-heal on a later nightly run.
FORECAST_HORIZON_DAYS = 15


def _get_coords(team: str) -> tuple[float, float] | None:
    """Return (lat, lon) for a team, or None if not found.

    Fixtures carry football-data.org full names ("FC Bayern München") while
    STADIUM_COORDS is keyed by the football-data.co.uk short names, so the
    lookup normalizes first.
    """
    from team_name_mapping import normalize_team_name

    canonical = normalize_team_name(team)
    return (
        STADIUM_COORDS.get(canonical)
        or STADIUM_COORDS.get(team)
        or STADIUM_COORDS.get(canonical.split()[0])
    )


def _weather_description(code: int) -> str:
    """Map WMO weather code → human-readable label."""
    if code == 0:
        return "Clear"
    if code in (1, 2, 3):
        return "Partly cloudy"
    if code in (45, 48):
        return "Foggy"
    if code in (51, 53, 55, 56, 57, 61, 63, 65, 66, 67):
        return "Rainy"
    if code in (71, 73, 75, 77):
        return "Snowy"
    if code in (80, 81, 82, 85, 86):
        return "Showers"
    if code in (95, 96, 99):
        return "Thunderstorm"
    return "Unknown"


def fetch_fixture_weather(home_team: str, match_date: str) -> dict:
    """Fetch single-day forecast for a fixture. Returns a weather dict."""
    from datetime import date as _date, timedelta

    coords = _get_coords(home_team)
    if coords is None:
        return {
            "WeatherDesc": "N/A",
            "TempMaxC": None,
            "PrecipMM": None,
            "WindKmh": None,
            "HumidityPct": None,
        }

    try:
        match_day = _date.fromisoformat(str(match_date)[:10])
    except ValueError:
        return {
            "WeatherDesc": "N/A",
            "TempMaxC": None,
            "PrecipMM": None,
            "WindKmh": None,
            "HumidityPct": None,
        }
    if match_day > _date.today() + timedelta(days=FORECAST_HORIZON_DAYS):
        return {
            "WeatherDesc": "N/A",
            "TempMaxC": None,
            "PrecipMM": None,
            "WindKmh": None,
            "HumidityPct": None,
        }

    lat, lon = coords
    params = {
        "latitude":         lat,
        "longitude":        lon,
        "daily":            DAILY_PARAMS,
        "hourly":           HOURLY_PARAMS,
        "timezone":         "Europe/Berlin",
        "start_date":       match_date,
        "end_date":         match_date,
    }
    try:
        resp = requests.get(FORECAST_URL, params=params, timeout=10)
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("daily", {})
        code = data.get("weather_code", [None])[0]
        return {
            "WeatherDesc": _weather_description(int(code)) if code is not None else "N/A",
            "TempMaxC":    data.get("temperature_2m_max", [None])[0],
            "PrecipMM":    data.get("precipitation_sum", [None])[0],
            "WindKmh":     data.get("wind_speed_10m_max", [None])[0],
            "HumidityPct": _humidity_at_16h(payload.get("hourly", {})),
        }
    except Exception as exc:  # noqa: BLE001
        print(f"  WARNING: weather fetch failed for {home_team} on {match_date}: {exc}")
        return {
            "WeatherDesc": "N/A",
            "TempMaxC": None,
            "PrecipMM": None,
            "WindKmh": None,
            "HumidityPct": None,
        }


def _humidity_at_16h(hourly: dict) -> float | None:
    """Relative humidity (%) at 16:00 local time, mirroring the shared core.

    Kickoff-weather context matters more than a daily average; fall back to
    the day's mean when the hourly series is missing.
    """
    times = hourly.get("time") or []
    values = hourly.get("relative_humidity_2m") or []
    if not times or not values or len(times) != len(values):
        numeric = [float(v) for v in values if v is not None]
        return round(sum(numeric) / len(numeric), 1) if numeric else None

    target_idx, best_delta = 0, None
    for i, stamp in enumerate(times):
        try:
            hour = int(str(stamp)[11:13])
        except (ValueError, IndexError):
            continue
        delta = abs(hour - 16)
        if best_delta is None or delta < best_delta:
            target_idx, best_delta = i, delta
    value = values[target_idx]
    return round(float(value), 1) if value is not None else None


def fetch_all_weather(
    fixtures_path: str = "data_files/upcoming_fixtures.csv",
    out_path: str = "data_files/raw/match_weather.csv",
) -> None:
    """Fetch forecast weather for all upcoming fixtures and write CSV."""
    fixtures_p = Path(fixtures_path)
    if not fixtures_p.exists():
        print(f"✗ Fixtures file not found: {fixtures_path}")
        return

    df = pd.read_csv(fixtures_path)
    if df.empty:
        print("  No upcoming fixtures to fetch weather for.")
        return

    date_col = next((c for c in ["Date", "MatchDate", "date"] if c in df.columns), None)
    home_col = next((c for c in ["HomeTeam", "home_team", "home"] if c in df.columns), None)
    if date_col is None or home_col is None:
        print("  ✗ Could not find Date/HomeTeam columns in fixtures.")
        return

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    print(f"  Fetching weather for {len(df)} fixtures…")

    for _, row in df.iterrows():
        match_date = str(row[date_col])[:10]          # YYYY-MM-DD
        home_team  = str(row[home_col])
        weather    = fetch_fixture_weather(home_team, match_date)
        rows.append({
            "Date":      match_date,
            "HomeTeam":  home_team,
            **weather,
        })
        time.sleep(0.05)   # polite rate limiting (Open-Meteo allows 10k/day free)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_path, index=False)
    print(f"  Saved {len(out_df)} rows -> {out_path}")


if __name__ == "__main__":
    fetch_all_weather()
    print("Weather data fetch complete.")
