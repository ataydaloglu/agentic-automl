"""Tests for the run cache."""
from automl_agent.runs import RunCache, cache_key


def test_key_ignores_param_order_and_changes_with_config():
    a = cache_key("d", 0, 5, "knn", {"n_neighbors": 5, "p": 2})
    assert a == cache_key("d", 0, 5, "knn", {"p": 2, "n_neighbors": 5})
    assert a != cache_key("d", 1, 5, "knn", {"n_neighbors": 5, "p": 2})
    assert a != cache_key("other", 0, 5, "knn", {"n_neighbors": 5, "p": 2})


def test_disk_cache_survives_new_instance(tmp_path):
    RunCache(tmp_path).put("k", {"val_score": 0.5})
    assert RunCache(tmp_path).get("k") == {"val_score": 0.5}
    assert RunCache(tmp_path).get("missing") is None
