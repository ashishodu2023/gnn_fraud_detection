import pytest
import pandas as pd
from pathlib import Path
import torch
from torch_geometric.data import HeteroData

from src.dataloader.data_loader import DataLoader
from src.config.config import Config

@pytest.fixture
def sample_transactions_csv(tmp_path):
    data = {
        'user_id': [1, 1, 2, 2, 3],
        'merchant_id': [101, 102, 101, 103, 102],
        'amount': [10.0, 20.0, 15.0, 25.0, 30.0],
        'time': ['2023-01-01 10:00:00', '2023-01-01 10:01:00', '2023-01-01 10:02:00', '2023-01-01 10:03:00', '2023-01-01 10:04:00'],
        'label': [0, 1, 0, 1, 0]
    }
    df = pd.DataFrame(data)
    file_path = tmp_path / "transactions.csv"
    df.to_csv(file_path, index=False)
    return file_path

@pytest.fixture
def mock_config(tmp_path, sample_transactions_csv):
    class MockConfig(Config):
        def __init__(self, transactions_path, fraud_path):
            self.TRANSACTIONS_PATH = transactions_path
            self.FRAUD_DATA_PATH = fraud_path
            self.TRANSACTIONS_URL = ""
            self.FRAUD_DATA_URL = ""
            self.DEVICE = torch.device("cpu")
            self.BATCH_SIZE = 64
            self.NUM_EPOCHS = 10
            self.LR = 1e-5
            self.HIDDEN_DIM = 32
            self.NEIGHBORS = [10, 10]
            self.API_HOST = "0.0.0.0"
            self.API_PORT = 8000
            self.MODEL_PATH = tmp_path / "model.pt"

        def download_if_needed(self, url, dest):
            pass # Mock download

    return MockConfig(sample_transactions_csv, tmp_path / "fraud.csv")

def test_load_transactions(mock_config, sample_transactions_csv):
    dl = DataLoader(mock_config)
    df = dl.load_transactions()
    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert dl.tx_df is not None
    assert 'time' in df.columns
    assert pd.api.types.is_datetime64_any_dtype(df['time'])

def test_load_transactions_once(mock_config, sample_transactions_csv):
    dl = DataLoader(mock_config)
    df1 = dl.load_transactions()
    df2 = dl.load_transactions()
    assert df1 is df2 # Should return the same DataFrame object

def test_build_graph(mock_config, sample_transactions_csv):
    dl = DataLoader(mock_config)
    dl.load_transactions()
    data = dl.build_graph()

    assert isinstance(data, HeteroData)
    assert "user" in data
    assert "merchant" in data
    assert ("user", "transacts", "merchant") in data.edge_types

    assert data["user"].x is not None
    assert data["merchant"].x is not None
    assert data["user","transacts","merchant"].edge_index is not None
    assert data["user","transacts","merchant"].edge_attr is not None
    assert data["user","transacts","merchant"].edge_label is not None

    # Check node features dimensions
    assert data["user"].x.shape[1] == 2 # mean, count
    assert data["merchant"].x.shape[1] == 2 # mean, count

    # Check edge attributes dimensions
    assert data["user","transacts","merchant"].edge_attr.shape[1] == 2 # amount, time_delta

    # Check time_delta calculation (first value should be mean, others actual delta)
    # The first time_delta is filled with the mean of the series
    time_deltas = (dl.tx_df["time"] - dl.tx_df["time"].shift()).dt.total_seconds()
    expected_first_time_delta = time_deltas.mean()
    assert torch.isclose(data["user","transacts","merchant"].edge_attr[0, 1], torch.tensor(expected_first_time_delta, dtype=torch.float))

    # Check user and merchant maps
    assert dl.user_map == {1: 0, 2: 1, 3: 2}
    assert dl.merch_map == {101: 0, 102: 1, 103: 2}
