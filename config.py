"""Static-site manifest configuration for the Bundesliga consumer.

The React exporter only needs the league identity block (key, display_name,
theme).  Bundesliga is not registered in ``pitch_oracle_core.BUILTIN_LEAGUES``,
so this repo hand-writes a small manifest config instead of deriving one from
the shared core.  Keep the attribute names aligned with the exporter's
``LEAGUE_CONFIG`` usage in ``scripts/export_static_site.py``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ThemeConfig:
    """Visual fallbacks consumed by the React theme (CSS variables)."""

    primary: str = "#D20515"        # Bundesliga red (app's "Bundesliga Classic" accent)
    primary_dark: str = "#8A0410"
    sidebar: str = "#faf5f6"
    page: str = "#ffffff"
    border: str = "#e9dcdf"
    muted: str = "#6b7280"


@dataclass(frozen=True)
class BundesligaManifest:
    key: str = "bundesliga"
    display_name: str = "Bundesliga"
    theme: ThemeConfig = ThemeConfig()


LEAGUE_CONFIG = BundesligaManifest()