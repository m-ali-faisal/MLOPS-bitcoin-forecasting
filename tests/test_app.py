import pytest
import json
from app.app import app

@pytest.fixture
def client():
    """Creates a test client for the Flask app."""
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

def test_health_endpoint(client):
    """Test GET /health returns 200 and correct JSON structure."""
    response = client.get('/health')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data['status'] == 'ok'
    assert 'model_version' in data

def test_predict_endpoint_default(client):
    """Test POST /predict with default parameters."""
    response = client.post('/predict', 
                           data=json.dumps({}), 
                           content_type='application/json')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data['forecast_days'] == 7
    assert len(data['predictions']) == 7

def test_predict_endpoint_custom_days(client):
    """Test POST /predict with custom forecast_days."""
    response = client.post('/predict', 
                           data=json.dumps({"forecast_days": 3}), 
                           content_type='application/json')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert len(data['predictions']) == 3

def test_predict_endpoint_invalid_json(client):
    """Test A2: Error handling for invalid JSON."""
    response = client.post('/predict', 
                           data="not a json", 
                           content_type='application/json')
    assert response.status_code == 400

def test_predict_endpoint_invalid_days(client):
    """Test A2: Error handling for out-of-bounds forecast_days."""
    response = client.post('/predict', 
                           data=json.dumps({"forecast_days": 50}), 
                           content_type='application/json')
    assert response.status_code == 400
    data = json.loads(response.data)
    assert 'error' in data

def test_metrics_endpoint(client):
    """Test GET /metrics returns 200."""
    response = client.get('/metrics')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert 'metrics' in data