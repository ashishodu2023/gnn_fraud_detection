import pytest
import json
from pathlib import Path
import os
import requests_mock

from src.config.config import Config

@pytest.fixture
def config_file(tmp_path):
    config_data = {
        "TRANSACTIONS_PATH": str(tmp_path / "transactions.csv"),
        "FRAUD_DATA_PATH": str(tmp_path / "fraud.csv"),
        "MODEL_PATH": str(tmp_path / "model.pt"),
        "TRANSACTIONS_URL": "http://example.com/transactions.csv",
        "FRAUD_DATA_URL": "http://example.com/fraud.csv",
        "BATCH_SIZE": 128,
        "NUM_EPOCHS": 5,
        "LR": 1e-4,
        "HIDDEN_DIM": 64,
        "NEIGHBORS": [5, 5],
        "API_HOST": "127.0.0.1",
        "API_PORT": 5000
    }
    path = tmp_path / "config.json"
    with open(path, "w") as f:
        json.dump(config_data, f)
    return path

@pytest.fixture
def empty_config_file(tmp_path):
    path = tmp_path / "empty_config.json"
    path.write_text("{}")
    return path

def test_config_loads_correctly(config_file):
    cfg = Config(str(config_file))
    assert cfg.TRANSACTIONS_PATH == config_file.parent / "transactions.csv"
    assert cfg.FRAUD_DATA_PATH == config_file.parent / "fraud.csv"
    assert cfg.MODEL_PATH == config_file.parent / "model.pt"
    assert cfg.TRANSACTIONS_URL == "http://example.com/transactions.csv"
    assert cfg.FRAUD_DATA_URL == "http://example.com/fraud.csv"
    assert cfg.BATCH_SIZE == 128
    assert cfg.NUM_EPOCHS == 5
    assert cfg.LR == 1e-4
    assert cfg.HIDDEN_DIM == 64
    assert cfg.NEIGHBORS == [5, 5]
    assert cfg.API_HOST == "127.0.0.1"
    assert cfg.API_PORT == 5000

def test_config_file_not_found():
    with pytest.raises(FileNotFoundError):
        Config("non_existent_config.json")

def test_config_with_environment_variable(config_file):
    os.environ["CONFIG_PATH"] = str(config_file)
    cfg = Config()
    assert cfg.API_PORT == 5000
    del os.environ["CONFIG_PATH"]

def test_download_if_needed_success(tmp_path, requests_mock):
    url = "http://test.com/data.csv"
    dest = tmp_path / "downloaded_data.csv"
    requests_mock.get(url, content=b"test data")

    cfg = Config(str(tmp_path / "config.json")) # Dummy config file
    cfg.download_if_needed(url, dest)

    assert dest.exists()
    assert dest.read_bytes() == b"test data"

def test_download_if_needed_file_exists(tmp_path, requests_mock):
    url = "http://test.com/data.csv"
    dest = tmp_path / "existing_data.csv"
    dest.write_text("already here")
    requests_mock.get(url, content=b"new data")

    cfg = Config(str(tmp_path / "config.json")) # Dummy config file
    cfg.download_if_needed(url, dest)

    assert dest.exists()
    assert dest.read_text() == "already here" # Should not be overwritten

def test_download_if_needed_http_error(tmp_path, requests_mock):
    url = "http://test.com/error.csv"
    dest = tmp_path / "error_data.csv"
    requests_mock.get(url, status_code=404)

    cfg = Config(str(tmp_path / "config.json")) # Dummy config file
    cfg.download_if_needed(url, dest)

    assert not dest.exists() # Should not create file on error

def test_download_if_needed_no_url(tmp_path, requests_mock):
    url = ""
    dest = tmp_path / "no_url_data.csv"
    requests_mock.get("http://test.com/data.csv", content=b"test data")

    cfg = Config(str(tmp_path / "config.json")) # Dummy config file
    cfg.download_if_needed(url, dest)

    assert not dest.exists()

def test_config_default_values(empty_config_file):
    cfg = Config(str(empty_config_file))
    assert cfg.BATCH_SIZE == 64
    assert cfg.NUM_EPOCHS == 10
    assert cfg.LR == 1e-5
    assert cfg.HIDDEN_DIM == 32
    assert cfg.NEIGHBORS == [10, 10]
    assert cfg.API_HOST == "0.0.0.0"
    assert cfg.API_PORT == 8000
