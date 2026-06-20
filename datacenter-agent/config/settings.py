"""
Centralized configuration for the Datacenter Anomaly Detection Agent.
All paths, thresholds, model parameters, and API settings live here.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ──────────────────────────────────────────────
# PATHS
# ──────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DCSIM_DIR = BASE_DIR.parent / "DCSIM"
DCSIM_OUTPUT_DIR = DCSIM_DIR / "output"

# Data files
TRAIN_PARQUET = DCSIM_OUTPUT_DIR / "dc_sim_train.parquet"
VAL_PARQUET = DCSIM_OUTPUT_DIR / "dc_sim_val.parquet"
TEST_PARQUET = DCSIM_OUTPUT_DIR / "dc_sim_test.parquet"
FULL_PARQUET = DCSIM_OUTPUT_DIR / "dc_sim_full_dataset.parquet"
ANOMALY_INDEX_CSV = DCSIM_OUTPUT_DIR / "dc_sim_anomaly_index.csv"

# Model artifacts
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)
IF_MODEL_PATH = MODELS_DIR / "isolation_forest.joblib"
LSTM_MODEL_PATH = MODELS_DIR / "lstm_autoencoder.pt"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
SENSOR_SCALER_PATH = MODELS_DIR / "sensor_scaler.joblib"
PREDICTOR_MODEL_PATH = MODELS_DIR / "predictor.joblib"

# Database
DB_DIR = BASE_DIR / "db"
DB_DIR.mkdir(exist_ok=True)
DB_PATH = DB_DIR / "events.db"

# Frontend
FRONTEND_DIR = BASE_DIR / "frontend"

# ──────────────────────────────────────────────
# SIMULATION / STREAMING
# ──────────────────────────────────────────────
STEP_SECONDS = 10                   # Simulation timestep
BUFFER_SIZE = 180                   # Rolling buffer depth (30 min at 10s intervals)
STREAM_SPEED_MULTIPLIER = 1.0       # 1.0 = real-time, 0 = as fast as possible

# ──────────────────────────────────────────────
# FEATURE ENGINEERING
# ──────────────────────────────────────────────

# Raw sensor columns used as model input (37 sensors)
SENSOR_COLUMNS = [
    # Power (10)
    "pwr_utility_voltage_v", "pwr_ats_state_mode", "pwr_ups_load_pct",
    "pwr_ups_battery_soc", "pwr_ups_runtime_remaining_min",
    "pwr_rack_draw_kw", "pwr_total_facility_kw",
    "pwr_pdu_phase_a_current_a", "pwr_pdu_phase_b_current_a", "pwr_pdu_phase_c_current_a",
    # Thermal (9)
    "env_cold_aisle_temp_c", "env_hot_aisle_temp_c", "env_ambient_humidity_pct",
    "env_dew_point_c", "mech_crac_fan_speed_rpm", "mech_chilled_water_flow_gpm",
    "mech_chw_supply_temp_c", "mech_chw_return_temp_c", "mech_chw_delta_t_c",
    # Environmental safety (5)
    "env_leak_detection_zone_a", "env_leak_detection_zone_b",
    "env_vesda_smoke_ppm", "env_door_contact_mez", "env_door_contact_whitespace",
    # IT (5)
    "it_cpu_utilization_pct", "it_network_ingress_mbps", "it_network_egress_mbps",
    "it_network_packet_loss_pct", "it_storage_io_mbps",
]

# Derived feature names (8 features computed from rolling buffer)
DERIVED_FEATURES = [
    "feat_cpu_vs_diurnal_delta",
    "feat_ups_discharge_rate",
    "feat_chw_delta_t",
    "feat_dew_point_margin",
    "feat_phase_imbalance_pct",
    "feat_network_asymmetry",
    "feat_rack_draw_per_cpu",
    "feat_cold_aisle_trend_5m",
]

# All features (37 raw + 8 derived = 45)
ALL_FEATURES = SENSOR_COLUMNS + DERIVED_FEATURES
NUM_FEATURES = len(ALL_FEATURES)    # 45

# Diurnal CPU expectation by hour (non-weekend mean)
DIURNAL_CPU_EXPECTED = {
    0: 21.5, 1: 21.5, 2: 21.5, 3: 21.5, 4: 21.5, 5: 21.5,
    6: 42.5, 7: 42.5, 8: 42.5,
    9: 65.0, 10: 65.0, 11: 65.0, 12: 65.0, 13: 65.0,
    14: 65.0, 15: 65.0, 16: 65.0,
    17: 52.5, 18: 52.5, 19: 52.5,
    20: 37.5, 21: 37.5, 22: 37.5, 23: 37.5,
}

# ──────────────────────────────────────────────
# MODEL PARAMETERS
# ──────────────────────────────────────────────

# Isolation Forest
IF_CONTAMINATION = 0.05             # Expected anomaly fraction in training (should be ~0 for clean data)
IF_N_ESTIMATORS = 200               # Number of trees
IF_RANDOM_STATE = 42

# LSTM Autoencoder
LSTM_WINDOW_SIZE = 60               # Sliding window: 60 steps = 10 minutes
LSTM_ENCODING_DIM = 16              # Bottleneck dimension
LSTM_EPOCHS = 50
LSTM_BATCH_SIZE = 256
LSTM_LEARNING_RATE = 0.001
LSTM_VALIDATION_SPLIT = 0.15

# ──────────────────────────────────────────────
# DETECTION THRESHOLDS
# ──────────────────────────────────────────────
ANOMALY_CONFIDENCE_THRESHOLD = 0.55     # Minimum confidence to trigger alert
SEVERITY_ALERT_THRESHOLD = 1            # Minimum severity to fire notification

# Ensemble weights (IF + LSTM)
ENSEMBLE_WEIGHT_IF = 0.4
ENSEMBLE_WEIGHT_LSTM = 0.6

# IF score sigmoid scaling factor
IF_SIGMOID_K = 5.0
# LSTM MSE sigmoid scaling factor and offset
LSTM_SIGMOID_K = 10.0
LSTM_MSE_THRESHOLD = 0.5               # Tuned after training

# ──────────────────────────────────────────────
# ALERT MANAGEMENT
# ──────────────────────────────────────────────
ALERT_COOLDOWN_SECONDS = 60             # Min seconds between alerts for same anomaly type
ALERT_RESOLUTION_WINDOW = 30           # Consecutive normal ticks before resolving an alert

# ──────────────────────────────────────────────
# SUBSYSTEM → SENSOR MAPPING (for map zone highlighting)
# ──────────────────────────────────────────────
SUBSYSTEM_SENSORS = {
    "POWER": [
        "pwr_utility_voltage_v", "pwr_ats_state_mode", "pwr_ups_load_pct",
        "pwr_ups_battery_soc", "pwr_ups_runtime_remaining_min",
        "pwr_rack_draw_kw", "pwr_total_facility_kw",
        "pwr_pdu_phase_a_current_a", "pwr_pdu_phase_b_current_a", "pwr_pdu_phase_c_current_a",
    ],
    "THERMAL": [
        "env_cold_aisle_temp_c", "env_hot_aisle_temp_c", "env_ambient_humidity_pct",
        "env_dew_point_c", "mech_crac_fan_speed_rpm", "mech_chilled_water_flow_gpm",
        "mech_chw_supply_temp_c", "mech_chw_return_temp_c", "mech_chw_delta_t_c",
    ],
    "ENVIRONMENTAL": [
        "env_leak_detection_zone_a", "env_leak_detection_zone_b",
        "env_vesda_smoke_ppm",
    ],
    "SECURITY": [
        "env_door_contact_mez", "env_door_contact_whitespace",
    ],
    "IT": [
        "it_cpu_utilization_pct", "it_network_ingress_mbps", "it_network_egress_mbps",
        "it_network_packet_loss_pct", "it_storage_io_mbps",
    ],
}

# Anomaly ID → subsystem mapping
ANOMALY_SUBSYSTEM = {
    "PWR-001": "POWER", "PWR-002": "POWER", "PWR-003": "POWER",
    "PWR-004": "POWER", "PWR-005": "POWER",
    "THERM-001": "THERMAL", "THERM-002": "THERMAL", "THERM-003": "THERMAL",
    "THERM-004": "THERMAL", "THERM-005": "THERMAL",
    "IT-001": "IT", "IT-002": "IT", "IT-003": "IT",
    "ENV-001": "ENVIRONMENTAL", "ENV-002": "SECURITY", "ENV-003": "ENVIRONMENTAL",
    "CASC-001": "COMPOSITE", "CASC-002": "COMPOSITE",
}

# Anomaly ID → human name
ANOMALY_NAMES = {
    "PWR-001": "Utility Grid Undervoltage",
    "PWR-002": "UPS Battery String Degradation",
    "PWR-003": "PDU Branch Silent Failure",
    "PWR-004": "Generator Failure to Start",
    "PWR-005": "Utility Brownout",
    "THERM-001": "CRAC Fan Bearing Wear",
    "THERM-002": "Chilled Water Slow Leak",
    "THERM-003": "Cold Aisle Containment Breach",
    "THERM-004": "High Humidity Excursion",
    "THERM-005": "Chilled Water Supply Temp Rise",
    "IT-001": "DDoS Network Flood",
    "IT-002": "CPU Runaway",
    "IT-003": "Network Brownout",
    "ENV-001": "VESDA Fire Pre-Alarm",
    "ENV-002": "Unauthorized Physical Access",
    "ENV-003": "Catastrophic Water Leak",
    "CASC-001": "Heat Cascade Event",
    "CASC-002": "Power-Cooling Cascade",
}

# ──────────────────────────────────────────────
# GEMINI / OPENROUTER API
# ──────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip().strip('"').strip("'")
OPENROUTE_API_KEY = os.getenv("OPENROUTE_API_KEY", "").strip().strip('"').strip("'")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "owl-alpha")
GEMINI_TEMPERATURE = 0.3
GEMINI_MAX_TOKENS = 500

# System prompt for the warning explainer
GEMINI_EXPLAINER_SYSTEM_PROMPT = """You are a Tier III datacenter operations expert.
When given anomaly detection data, explain in plain language.
Structure your response exactly as:
What is Happening: [One clear sentence explaining the issue]
Why it Matters: [One clear sentence of the risk to operations]
Recommended Actions:
- [Immediate containment action 1]
- [Immediate containment action 2]

Do NOT use any markdown characters like double asterisks (**), hashes (#), or other styling symbols. Write in clean, plain text."""

# System prompt for the chatbot
GEMINI_CHATBOT_SYSTEM_PROMPT = """You are an AI assistant for a Tier III datacenter monitoring system.
You have access to real-time sensor data, anomaly detection history, and system status.
Answer questions about:
- Current datacenter status and sensor readings
- Historical anomalies and trends
- Recommended actions for ongoing issues
Be concise, factual, and use datacenter terminology.
If you don't have data to answer a question, say so clearly."""

# ──────────────────────────────────────────────
# API SERVER
# ──────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000
CORS_ORIGINS = ["*"]                # Allow all origins for development

# ──────────────────────────────────────────────
# RAG — ChromaDB + Gemini Embeddings
# ──────────────────────────────────────────────
CHROMA_DIR = DB_DIR / "chroma"
CHROMA_DIR.mkdir(exist_ok=True)
KNOWLEDGE_DIR = BASE_DIR / "knowledge"

# ChromaDB collection names
CHROMA_COLLECTION_EVENTS = "anomaly_events"
CHROMA_COLLECTION_SENSORS = "sensor_docs"
CHROMA_COLLECTION_RULES = "datacenter_rules"
CHROMA_COLLECTION_PROCEDURES = "procedures"

# Embedding model
GEMINI_EMBEDDING_MODEL = "text-embedding-004"
RAG_CHUNK_SIZE = 500                # Max tokens per chunk
RAG_TOP_K = 5                       # Number of results to retrieve per query

# ──────────────────────────────────────────────
# MCP SERVER
# ──────────────────────────────────────────────
MCP_SERVER_NAME = "Datacenter Agent"
MCP_TRANSPORT = "stdio"             # "stdio" for local, "sse" for remote

# ──────────────────────────────────────────────
# SECURITY & AUTHENTICATION
# ──────────────────────────────────────────────
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "super-secret-key-for-owl-agent-1234567890")
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_MINUTES = 60

