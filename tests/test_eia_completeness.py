from unittest.mock import Mock

import pytest

from src.data.eia_client import load_storage_data_cached


def test_incomplete_response_does_not_poison_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("EIA_API_KEY", "test")
    rows = [{"period": "2025-01-03", "value": "400000"}]
    response = Mock()
    response.json.return_value = {"response": {"total": "2", "data": rows}}
    monkeypatch.setattr("src.data.eia_client.requests.get", Mock(return_value=response))
    cache = tmp_path / "storage.csv"
    args = ("2025-01-03", "2025-01-10", cache)
    with pytest.raises(RuntimeError, match="1 of 2"):
        load_storage_data_cached(*args)
    assert not cache.exists()

    rows.append({"period": "2025-01-10", "value": "410000"})
    assert load_storage_data_cached(*args)["storage_kbbl"].tolist() == [400000, 410000]
    assert cache.exists()
