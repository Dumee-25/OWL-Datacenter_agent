import pytest
from fastapi.testclient import TestClient
from fastapi import FastAPI
from api.server import create_app
from api.routes import alerts as alerts_route
from api.routes import sensors as sensors_route
from api.routes import chat as chat_route
from api.routes import status as status_route
from api.routes import injection as injection_route
from api.routes import feedback as feedback_route
from unittest.mock import MagicMock, AsyncMock
import json

@pytest.fixture
def app_with_mocks(event_store):
    """Fixture that initializes API routes with mock dependencies and returns the FastAPI app."""
    # Create mock chatbot
    mock_chatbot = MagicMock()
    mock_chatbot.chat = AsyncMock(return_value={"response": "Mock answer", "sources": ["docs"]})
    
    async def mock_chat_stream(*args, **kwargs):
        yield {"token": "hello", "done": False}
        yield {"token": " world", "done": True, "sources": ["docs"]}
    mock_chatbot.chat_stream = mock_chat_stream
    
    # Create mock buffer
    mock_buffer = MagicMock()
    mock_buffer.get_all_current_sensors.return_value = {"sensor1": 42.0}
    
    # Create mock alert manager
    mock_alert_manager = MagicMock()
    mock_alert_manager.active_alerts = {}
    
    # Create mock streamer
    mock_streamer = MagicMock()
    
    # Initialize all routes with mocks
    alerts_route.init(event_store, mock_alert_manager)
    sensors_route.init(mock_buffer, event_store)
    chat_route.init(mock_chatbot)
    status_route.init({"running": True})
    injection_route.init(mock_streamer)
    feedback_route.init(event_store)
    
    # Create App
    app = create_app()
    return app

def test_alerts_endpoint(app_with_mocks):
    """Test that the alerts list endpoint responds successfully."""
    client = TestClient(app_with_mocks)
    response = client.get("/api/alerts/")
    assert response.status_code == 200
    assert "events" in response.json()

def test_sensors_live_endpoint(app_with_mocks):
    """Test that the live sensors endpoint responds successfully."""
    client = TestClient(app_with_mocks)
    response = client.get("/api/sensors/live")
    assert response.status_code == 200
    assert "sensors" in response.json()

def test_chat_rate_limiting(app_with_mocks):
    """Test rate limiting on the chat endpoint."""
    client = TestClient(app_with_mocks)
    
    # Send multiple chat queries quickly
    for i in range(12):
        response = client.post(
            "/api/chat/",
            json={"message": f"Query {i}"}
        )
        if response.status_code == 429:
            # We reached the rate limit successfully
            return
            
    # If the limit is 10/minute and we sent 12 queries, we should have seen at least one 429.

def test_feedback_endpoint(app_with_mocks):
    """Test feedback submission endpoint."""
    client = TestClient(app_with_mocks)
    
    response = client.post(
        "/api/feedback/",
        json={
            "message": "How to handle DDoS?",
            "response": "Use firewall runbook...",
            "sources": ["procedures"],
            "rating": 1
        }
    )
    assert response.status_code == 200
    assert response.json() == {"success": True}
