import pytest
from unittest.mock import MagicMock, AsyncMock
from rag.retriever import ContextWindowManager, RAGRetriever

@pytest.fixture
def mock_knowledge_store():
    """Mock database store for ChromaDB queries."""
    store = MagicMock()
    # Simple search return value
    store.search = AsyncMock(return_value=[
        {"collection": "runbooks", "document": "DDoS runbook details...", "distance": 0.2},
        {"collection": "thresholds", "document": "Network ingress limits...", "distance": 0.4}
    ])
    return store

@pytest.fixture
def mock_router():
    """Mock query router."""
    router = MagicMock()
    router.route = AsyncMock(return_value=["runbooks", "thresholds"])
    return router

@pytest.fixture
def mock_reranker():
    """Mock reranker."""
    reranker = MagicMock()
    
    async def mock_rerank(query, results, top_k):
        return results[:top_k]
    reranker.rerank = mock_rerank
    return reranker

def test_context_window_manager():
    """Test token budgeting and structure of the context window manager."""
    manager = ContextWindowManager(max_tokens=200)
    
    results = [
        {"collection": "runbooks", "document": "DDoS recovery steps.", "distance": 0.1}
    ]
    live_sensors = {"it_network_ingress_mbps": 9500.0}
    active_alerts = {"IT-001": {"anomaly_name": "DDoS Network Spike", "severity": 2}}
    
    context = manager.build_context(results, live_sensors, active_alerts)
    
    assert "=== ACTIVE ALERTS ===" in context
    assert "DDoS Network Spike" in context
    assert "=== RELEVANT KNOWLEDGE ===" in context
    assert "DDoS recovery steps" in context
    assert "=== LIVE SENSORS ===" in context

@pytest.mark.asyncio
async def test_retriever_pipeline(mock_knowledge_store, mock_router, mock_reranker):
    """Test the full retrieval pipeline builds correct chatbot prompts and sources."""
    # We construct a retriever instance
    retriever = RAGRetriever(
        store=mock_knowledge_store,
        router=mock_router,
        reranker=mock_reranker
    )
    
    user_msg = "How do I handle DDoS spikes?"
    system_prompt = "You are OWL."
    live_sensors = {"it_network_ingress_mbps": 9500.0}
    
    # We mock _retrieve_sql_context since it tries to query sqlite
    retriever._retrieve_sql_context = AsyncMock(return_value="[SQL Context: 2 events found]")
    
    prompt, sources = await retriever.build_chatbot_prompt_and_sources(
        user_message=user_msg,
        system_prompt=system_prompt,
        top_k=2,
        live_sensors=live_sensors,
        active_alerts={}
    )
    
    # Verify prompt details
    assert "You are OWL." in prompt
    assert "=== USER QUESTION ===" in prompt
    assert user_msg in prompt
    assert "[SQL Context:" in prompt
    
    # Verify sources
    assert "runbooks" in sources
    assert "thresholds" in sources
    assert "SQLite Event Database" in sources
