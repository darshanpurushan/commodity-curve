from datetime import date
from unittest.mock import patch

import pandas as pd
import pytest

from src.data.futures_data import fetch_curve_snapshot


def test_snapshot_skips_invalid_latest_quotes_without_backfilling():
    with patch("yfinance.Ticker") as ticker:
        ticker.return_value.history.side_effect = [
            pd.DataFrame({"Close": [70., price]})
            for price in [float("nan"), float("inf"), -5., "bad", 71.]
        ]
        snapshot = fetch_curve_snapshot(date(2025, 1, 10), n_months=5)
    assert snapshot["months_to_expiry"].tolist() == [2, 4]
    assert snapshot["price"].tolist() == [-5., 71.]


def test_snapshot_requires_at_least_one_usable_contract():
    with patch("yfinance.Ticker") as ticker:
        ticker.return_value.history.return_value = pd.DataFrame({"Close": [float("-inf")]})
        with pytest.raises(RuntimeError, match="No contract data"):
            fetch_curve_snapshot(date(2025, 1, 10), n_months=1)
