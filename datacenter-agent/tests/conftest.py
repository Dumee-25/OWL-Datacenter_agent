import pytest
import asyncio
from pathlib import Path
from unittest.mock import MagicMock, AsyncMock
from agent.event_store import AsyncEventStore

@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for each test case."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()

@pytest.fixture
async def event_store():
    """Provides an in-memory database instance of AsyncEventStore."""
    # SQLite in-memory database
    store = AsyncEventStore(db_path=Path(":memory:"))
    await store.initialize()
    yield store
    await store.close()

@pytest.fixture
def sample_snapshot():
    """A standard mock sensor telemetry snapshot."""
    return {
        "timestamp_utc": "2026-06-10T12:00:00Z",
        "pwr_utility_voltage_v": 230.2,
        "pwr_ats_state_mode": 1,
        "pwr_ups_load_pct": 42.5,
        "pwr_ups_battery_soc": 100.0,
        "pwr_ups_runtime_remaining_min": 45.0,
        "pwr_rack_draw_kw": 12.4,
        "pwr_total_facility_kw": 124.5,
        "pwr_pdu_phase_a_current_a": 18.2,
        "pwr_pdu_phase_b_current_a": 17.9,
        "pwr_pdu_phase_c_current_a": 18.0,
        "env_cold_aisle_temp_c": 21.5,
        "env_hot_aisle_temp_c": 31.8,
        "env_ambient_humidity_pct": 45.2,
        "env_dew_point_c": 11.2,
        "mech_crac_fan_speed_rpm": 1200,
        "mech_chilled_water_flow_gpm": 85.0,
        "mech_chw_supply_temp_c": 7.2,
        "mech_chw_return_temp_c": 12.8,
        "mech_chw_delta_t_c": 5.6,
        "env_leak_detection_zone_a": 0,
        "env_leak_detection_zone_b": 0,
        "env_vesda_smoke_ppm": 0.02,
        "env_door_contact_mez": 0,
        "env_door_contact_whitespace": 0,
        "it_cpu_utilization_pct": 52.4,
        "it_network_ingress_mbps": 450.0,
        "it_network_egress_mbps": 480.0,
        "it_network_packet_loss_pct": 0.0,
        "it_storage_io_mbps": 120.0
    }

@pytest.fixture
def mock_gemini_client():
    """Mock GeminiClient that yields responses synchronously or asynchronously."""
    client = MagicMock()
    client.generate = AsyncMock(return_value="Mocked Gemini Response")
    
    async def mock_generate_stream(*args, **kwargs):
        yield "Token1 "
        yield "Token2 "
        yield "Token3"
    client.generate_stream = mock_generate_stream
    return client
