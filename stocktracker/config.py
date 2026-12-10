"""Project settings, read from config/settings.json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SETTINGS_FILE = ROOT / "config" / "settings.json"


@dataclass(frozen=True)
class Style:
    """One way of trading.

    weekly     decide once a week after the week's last close, else every day
    hold_days  1 = sell at the entry day's close, 5 = sell Friday's close
    top_n      most stocks bought per decision
    """
    name: str
    weekly: bool
    hold_days: int
    top_n: int

    def describe(self) -> str:
        when = "once a week" if self.weekly else "every day"
        exit_ = "same-day close" if self.hold_days == 1 else f"close {self.hold_days} trading days later"
        return f"{when}, top {self.top_n}, buy next open, sell at {exit_}"


def load() -> dict:
    s = json.loads(SETTINGS_FILE.read_text())
    s["holdout_start"] = pd.Timestamp(s["holdout_start"])
    s["styles"] = {k: Style(k, **v) for k, v in s["styles"].items()}
    return s
