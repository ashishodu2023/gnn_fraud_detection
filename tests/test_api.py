import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock

from src.api.api import FraudAPI

@pytest.fixture
def mock_model():
    model = Mock()
    model.predict_proba.return_value = 0.75
    return model

@pytest.fixture
def mock_dataloader():
    dl = Mock()
    dl.user_map = {1: 0, 2: 1}
    dl.merch_map = {101: 0, 102: 1}
    return dl

@pytest.fixture
def mock_config_api():
    class MockConfig:
        API_HOST = "0.0.0.0"
        API_PORT = 8000
    return MockConfig()

@pytest.fixture
def client(mock_model, mock_dataloader, mock_config_api):
    api = FraudAPI(mock_model, mock_dataloader, mock_config_api)
    return TestClient(api.app)

def test_predict_success(client, mock_model):
    response = client.post(
        "/predict",
        json={
            "user_id": 1,
            "merchant_id": 101,
            "amount": 100.0,
            "time": "2023-01-01T12:00:00"
        }
    )
    assert response.status_code == 200
    assert response.json() == {"fraud_probability": 0.75}
    mock_model.predict_proba.assert_called_once_with(0, 0, [100.0, 0.0])

def test_predict_unknown_user_id(client):
    response = client.post(
        "/predict",
        json={
            "user_id": 999, # Unknown ID
            "merchant_id": 101,
            "amount": 100.0,
            "time": "2023-01-01T12:00:00"
        }
    )
    assert response.status_code == 400
    assert response.json() == {"detail": "Unknown IDs"}

def test_predict_unknown_merchant_id(client):
    response = client.post(
        "/predict",
        json={
            "user_id": 1,
            "merchant_id": 999, # Unknown ID
            "amount": 100.0,
            "time": "2023-01-01T12:00:00"
        }
    )
    assert response.status_code == 400
    assert response.json() == {"detail": "Unknown IDs"}

def test_predict_invalid_amount(client):
    response = client.post(
        "/predict",
        json={
            "user_id": 1,
            "merchant_id": 101,
            "amount": -10.0, # Invalid amount
            "time": "2023-01-01T12:00:00"
        }
    )
    assert response.status_code == 422 # Unprocessable Entity for validation errors

def test_predict_missing_field(client):
    response = client.post(
        "/predict",
        json={
            "user_id": 1,
            "merchant_id": 101,
            "amount": 100.0
            # "time" is missing
        }
    )
    assert response.status_code == 422
