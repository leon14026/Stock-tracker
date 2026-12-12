"""Run offline with python -m unittest discover -s tests -p test_market_cache.py."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from stocktracker import data, marketcall


class MarketCacheTest(unittest.TestCase):
    def test_short_download_preserves_history_and_scores_pick(self):
        dates = pd.to_datetime(["2020-01-02", "2024-01-02", "2024-01-03"])
        dates.name = "Date"
        full = pd.DataFrame(100.0, index=dates, columns=data.COLUMNS)
        short = full.iloc[1:].copy()
        short.loc[dates[-1], "Close"] = 110.0
        yf = Mock()
        yf.download.return_value = pd.concat({"SU.TO": short, "OTHER": short}, axis=1)
        picks = pd.DataFrame([dict(date="2024-01-01", expert="A", company="Suncor",
                                   ticker="SU.TO", source="test")])
        with tempfile.TemporaryDirectory() as temp, patch.object(data, "DATA_DIR", Path(temp)):
            full.to_csv(data._cache_path(data.MARKET_TICKER))
            path = data._cache_path("SU.TO")
            full.to_csv(path)
            before = path.read_bytes()
            with patch.dict(sys.modules, {"yfinance": yf}):
                self.assertEqual(data.fetch_batch(["SU.TO", "OTHER"]), [])
            self.assertEqual(path.read_bytes(), before)
            self.assertFalse(data._cache_path("OTHER").exists())
            with patch.object(marketcall, "load_picks", return_value=picks), \
                    patch.object(marketcall, "load_state", return_value={}):
                self.assertEqual(marketcall.score()["picks"][0]["ret_pct"], 10.0)
