import pytest
import torch
from torch_geometric.data import HeteroData
from src.model.model import GNNModel, BaseGNN
from src.config.config import Config

@pytest.fixture
def sample_hetero_data():
    data = HeteroData()
    data["user"].x = torch.randn(3, 16)  # 3 users, 16 features
    data["merchant"].x = torch.randn(4, 16) # 4 merchants, 16 features
    data["user", "transacts", "merchant"].edge_index = torch.tensor([
        [0, 0, 1, 2],
        [0, 1, 2, 3]
    ], dtype=torch.long)
    data["user", "transacts", "merchant"].edge_attr = torch.randn(4, 2) # 4 edges, 2 features
    data["user", "transacts", "merchant"].edge_label = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    return data

@pytest.fixture
def mock_config_model(tmp_path):
    class MockConfig(Config):
        def __init__(self):
            self.DEVICE = torch.device("cpu")
            self.BATCH_SIZE = 2
            self.NUM_EPOCHS = 1
            self.LR = 0.01
            self.HIDDEN_DIM = 16
            self.NEIGHBORS = [1, 1]
            self.MODEL_PATH = tmp_path / "test_model.pt"

    return MockConfig()

def test_base_gnn_forward(sample_hetero_data):
    hidden_dim = 16
    base_gnn = BaseGNN(hidden_dim)
    user_x = sample_hetero_data["user"].x
    edge_index = sample_hetero_data["user", "transacts", "merchant"].edge_index

    # Test with dummy input for a single node type
    output = base_gnn(user_x, edge_index)
    assert output.shape == user_x.shape

def test_gnn_model_initialization(sample_hetero_data, mock_config_model):
    model = GNNModel(sample_hetero_data, mock_config_model)
    assert model.gnn is not None
    assert model.lin1 is not None
    assert model.lin2 is not None
    assert model.device == torch.device("cpu")

def test_gnn_model_train(sample_hetero_data, mock_config_model):
    model = GNNModel(sample_hetero_data, mock_config_model)
    # Ensure model is trainable (no errors during training loop)
    model.train()
    assert mock_config_model.MODEL_PATH.exists()

def test_gnn_model_load_and_predict(sample_hetero_data, mock_config_model):
    # Train and save a model first
    model_train = GNNModel(sample_hetero_data, mock_config_model)
    model_train.train()

    # Load the model
    model_load = GNNModel(sample_hetero_data, mock_config_model)
    model_load.load()

    # Test prediction
    u_idx = 0
    m_idx = 0
    feat = [100.0, 50.0]
    prob = model_load.predict_proba(u_idx, m_idx, feat)
    assert isinstance(prob, float)
    assert 0.0 <= prob <= 1.0

    # Test with different indices
    u_idx = 1
    m_idx = 2
    feat = [200.0, 10.0]
    prob = model_load.predict_proba(u_idx, m_idx, feat)
    assert isinstance(prob, float)
    assert 0.0 <= prob <= 1.0
