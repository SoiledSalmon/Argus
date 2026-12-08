"""Where real datasets live: $RADAR_DATA if set, else <repo>/data (gitignored)."""
import os
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]


def data_dir() -> Path:
    return Path(os.environ.get("RADAR_DATA", _REPO / "data"))
