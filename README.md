<p align="center">
  <h1 align="center">🦉 OWL — Tier III Datacenter AI Operations Platform</h1>
  <p align="center">
    <strong>Operations Watchdog & Liaison</strong><br/>
    Real-time anomaly detection, RAG-powered AI assistant, and intelligent reporting<br/>for Tier III datacenter infrastructure.
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react&logoColor=black" />
  <img src="https://img.shields.io/badge/FastAPI-0.104%2B-009688?style=flat-square&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/Gemini-3.1_Pro-4285F4?style=flat-square&logo=google&logoColor=white" />
  <img src="https://img.shields.io/badge/ChromaDB-Vector_Store-FF6F00?style=flat-square" />
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
</p>

---

## 📑 Table of Contents

1. [Overview](#overview)
2. [System Architecture](#-system-architecture)
3. [Project Structure](#-project-structure)
4. [Module Deep Dive](#-module-deep-dive)
   - [DCSIM — Simulation Engine](#1-dcsim--simulation-engine)
   - [datacenter-agent — OWL Backend](#2-datacenter-agent--owl-backend)
   - [frontend-react — Operations Console](#3-frontend-react--operations-console)
5. [Installation & Setup](#-installation--setup)
6. [API Reference](#-api-reference)
7. [RAG Pipeline Architecture](#-rag-pipeline-architecture)
8. [Anomaly Detection Engine](#-anomaly-detection-engine)
9. [Data Schema Reference](#-data-schema-reference)
10. [Configuration Reference](#%EF%B8%8F-configuration-reference)
11. [MCP Server](#-mcp-server)
12. [Usage Guide](#-usage-guide)
13. [AI Performance & Cost Evaluation](#-ai-performance--cost-evaluation)
14. [Ethical Constraints](#-ethical-constraints)
15. [Environment Variables](#-environment-variables)
16. [Tech Stack](#-tech-stack)
17. [License](#-license)

---

## Overview

**OWL (Operations Watchdog & Liaison)** is an end-to-end AI-driven datacenter operations platform consisting of three tightly integrated components:

| Component | Role |
|---|---|
| **DCSIM** | Generates realistic, labeled Tier III datacenter telemetry (18 months, ~4.7M rows, 44 columns, 18 anomaly types) |
| **datacenter-agent** | Consumes telemetry in real-time, runs an ML ensemble (Isolation Forest + LSTM Autoencoder), triggers alerts with Gemini-powered RCA, and exposes a hybrid RAG chatbot |
| **frontend-react** | Premium Cupertino-style glassmorphism operations console with live WebSocket dashboards, interactive topology map, and AI chat interface |

The system is designed to simulate a **complete datacenter operations workflow**: from physical sensor data generation, through automated anomaly detection and AI-driven root cause analysis, to operator-facing dashboards and printable PDF incident reports.

---

## 🏗️ System Architecture

```mermaid
graph TD
    subgraph DCSIM["<b>DCSIM Simulation Engine</b>"]
        SIM[Datacenter Simulator] --> GEN[Dataset Generator]
        GEN --> PQ[(Parquet Files)]
    end

    subgraph BACKEND["<b>datacenter-agent (OWL Backend)</b>"]
        PQ --> STR[Parquet Streamer]
        STR -- 10s ticks --> BUF[Rolling Buffer<br/>180 samples / 30 min]
        BUF --> FE_ENG[Feature Engine<br/>37 raw + 8 derived = 45 features]
        
        FE_ENG --> DET[Ensemble Detector]
        
        subgraph ML["Detection Ensemble"]
            IF[Isolation Forest<br/>Point Anomaly] 
            LSTM[LSTM Autoencoder<br/>Sequence Anomaly]
        end
        DET --> IF
        DET --> LSTM
        IF --> ENS[Ensemble Decision<br/>IF 40% + LSTM 60%]
        LSTM --> ENS
        
        ENS --> AM[Alert Manager<br/>State Machine]
        AM -- onset/escalation --> EXP[Gemini Explainer<br/>Natural Language RCA]
        EXP --> ES[(SQLite Event Store)]
        ES --> IDX[RAG Indexer]
        IDX --> CDB[(ChromaDB<br/>4 Collections)]
        
        subgraph RAG["Hybrid RAG Pipeline"]
            QR[Query Router] --> HS[Hybrid Search<br/>Vector + Keyword]
            HS --> RR[Combined Re-Ranker<br/>Recency + LLM]
            RR --> CWM[Context Window Manager]
        end
        
        CDB --> QR
        ES --> CWM
        CWM --> OWL_BOT[OWL Chatbot<br/>Gemini 3.1 Pro]
        
        OWL_BOT --> API[FastAPI Server]
        ES --> PDF[PDF Report Engine<br/>ReportLab Platypus]
        PDF --> API
        AM --> WS[WebSocket Server]
    end

    subgraph FRONTEND["<b>frontend-react (Vite + React 19)</b>"]
        API -- REST --> UI[Operations Console]
        WS -- Real-time --> UI
        UI --> MAP[Topology Map]
        UI --> SPARK[Sensor Sparklines]
        UI --> ALERTS_UI[Incident Log]
        UI --> CHAT[OWL Chat Panel]
        UI --> INJ[Anomaly Injector]
    end
```

---

## 📁 Project Structure

```
OWL/
├── DCSIM/                              # Tier III Datacenter Simulation Engine
│   ├── datacenter_simulator.py         # Core simulation — sensor state machines, anomaly injector
│   ├── generate_dataset.py             # Main runner — generates Parquet/CSV output files
│   ├── feature_engineering.py          # Derived feature computation (8 features)
│   ├── live_inference.py               # Real-time rule-based inference engine
│   ├── README.md                       # Simulation documentation & anomaly catalog
│   └── output/                         # Generated datasets (Parquet + CSV)
│       ├── dc_sim_full_dataset.parquet # Full 18-month dataset (~24 MB)
│       ├── dc_sim_train.parquet        # Training partition (70%)
│       ├── dc_sim_val.parquet          # Validation partition (15%)
│       ├── dc_sim_test.parquet         # Temporal holdout — last 3 months (15%)
│       └── dc_sim_anomaly_index.csv    # 106 anomaly events with UUIDs
│
├── datacenter-agent/                   # OWL Backend — FastAPI + ML + RAG
│   ├── main.py                         # Entry point — orchestrates all subsystems
│   ├── app_context.py                  # Dependency injection container
│   ├── gemini_client.py                # Shared async Gemini API client
│   ├── requirements.txt                # Python dependencies
│   ├── .env                            # API keys (not committed)
│   ├── config/
│   │   └── settings.py                 # Centralized configuration (256 lines)
│   ├── agent/                          # Core detection loop
│   │   ├── streamer.py                 # Parquet row-by-row emitter with injection support
│   │   ├── buffer.py                   # Rolling buffer (180 samples = 30 min)
│   │   ├── features.py                 # 45-feature computation engine
│   │   ├── detector.py                 # Ensemble: IF + LSTM-AE with severity classification
│   │   ├── alert_manager.py            # Alert state machine (onset → active → resolved)
│   │   ├── event_store.py              # Async SQLite event database (aiosqlite)
│   │   └── gemini_explainer.py         # Gemini-powered natural language RCA
│   ├── rag/                            # Hybrid RAG Pipeline
│   │   ├── base.py                     # ABCs: BaseEmbedder, BaseChunker, BaseRetriever
│   │   ├── chunking.py                 # 5 chunking strategies (Markdown, Sensor, Procedure, etc.)
│   │   ├── embeddings.py               # Gemini text-embedding-004 with fallback
│   │   ├── knowledge_store.py          # ChromaDB wrapper with self-healing dimension repair
│   │   ├── indexer.py                  # Startup knowledge indexing across 4 collections
│   │   ├── retriever.py                # Hybrid retrieval + SQL context fusion
│   │   ├── query_router.py             # Intent classification + collection routing
│   │   └── reranker.py                 # RecencyReRanker + LLMReRanker pipeline
│   ├── api/                            # FastAPI REST + WebSocket Server
│   │   ├── server.py                   # App factory with CORS
│   │   ├── websocket.py                # /ws/live real-time sensor + alert push
│   │   ├── gemini_chatbot.py           # RAG-enhanced chatbot with report link injection
│   │   ├── reports.py                  # PDF report generator (RCA + Operations Summary)
│   │   └── routes/                     # REST API route modules
│   │       ├── alerts.py               # Alert CRUD + PDF report downloads
│   │       ├── chat.py                 # POST /api/chat — Gemini + RAG chatbot
│   │       ├── sensors.py              # Current readings + historical data
│   │       ├── injection.py            # Anomaly injection for testing
│   │       └── status.py              # System health and agent state
│   ├── knowledge/                      # Static knowledge documents for RAG indexing
│   │   ├── anomaly_catalog.md          # 18 anomaly type definitions + severity criteria
│   │   ├── procedures.md               # Step-by-step remediation procedures
│   │   └── sensor_schemas.md           # 37 sensor specifications (units, ranges, thresholds)
│   ├── training/                       # Offline ML model training scripts
│   │   ├── prepare_dataset.py          # Data prep — filter, feature engineer, create windows
│   │   ├── train_isolation_forest.py   # IF training on normal-only feature vectors
│   │   └── train_lstm_autoencoder.py   # LSTM-AE training on sliding windows
│   ├── models/                         # Trained model artifacts (binary)
│   │   ├── isolation_forest.joblib     # Trained IF model (~2.7 MB)
│   │   ├── lstm_autoencoder.pt         # Trained LSTM-AE weights (~225 KB)
│   │   ├── scaler.joblib               # Z-score normalizer
│   │   └── sensor_scaler.joblib        # Per-sensor scaler
│   ├── mcp_server/                     # Model Context Protocol server
│   │   └── server.py                   # 9 tools + 3 resources via FastMCP
│   └── db/                             # Runtime databases (auto-created)
│       ├── events.db                   # SQLite — anomaly events + sensor snapshots
│       └── chroma/                     # ChromaDB vector store
│
└── frontend-react/                     # Vite + React 19 Operations Console
    ├── index.html                      # Entry HTML
    ├── package.json                    # React 19, Chart.js, react-markdown
    ├── vite.config.js                  # Vite configuration
    └── src/
        ├── main.jsx                    # React mount point
        ├── index.css                   # Global styles — animated mesh background
        ├── App.jsx                     # Layout — split panel + segmented navigation
        ├── App.css                     # Cupertino glassmorphism design system
        ├── components/
        │   ├── DatacenterMap.jsx/.css   # SVG topology map with zone highlighting
        │   ├── SensorGrid.jsx/.css      # Sparkline grid with live WebSocket updates
        │   ├── AlertPanel.jsx/.css      # Incident log with PDF download buttons
        │   ├── AnomalyInjector.jsx/.css # Anomaly injection control panel
        │   └── Chatbot.jsx/.css         # OWL AI chat interface with source citations
        └── hooks/
            └── useWebSocket.js          # WebSocket hook — sensor + alert streaming
```

---

## 🔬 Module Deep Dive

### 1. DCSIM — Simulation Engine

A rigorous labeled multivariate time-series generator modeling a Tier III datacenter with Sri Lankan climate offsets.

#### Key Capabilities
- **Scale**: 18 months of 10-second resolution data (~4.7M rows at full fraction)
- **Fidelity**: 37 raw sensor channels across 5 subsystems + 8 temporal columns
- **Anomalies**: 18 distinct anomaly types, 106 total scheduled events with realistic severity escalation profiles
- **Labels**: 8-column label schema including severity levels (0–3), onset phases (PRE_ANOMALY → ONSET → PEAK → RECOVERY → NORMAL), and 5-minute precursor drift windows
- **Physical Realism**: 7 enforced inter-sensor correlation rules (N-1 through N-7)
- **Noise Model**: Electrical ±0.5%, temperature ±0.3°C, flow ±1.5%
- **Seasonal Variation**: ±3°C ambient offset per Sri Lanka quarterly climate; THERM-004 clustered in Q2/Q3 (southwest monsoon)

#### Anomaly Catalog (18 Types)

| ID | Name | Subsystem | Events | Duration Range |
|---|---|---|---|---|
| PWR-001 | Utility Grid Undervoltage | POWER | 14 | 11–45 min |
| PWR-002 | UPS Battery String Degradation | POWER | 3 | 30–90 days (chronic) |
| PWR-003 | PDU Branch Silent Failure | POWER | 6 | 30–240 min |
| PWR-004 | Generator Failure to Start | POWER | 2 | 8–16 min |
| PWR-005 | Utility Brownout | POWER | 20 | 15–120 min |
| THERM-001 | CRAC Fan Bearing Wear | THERMAL | 4 | 7–22 days (chronic) |
| THERM-002 | Chilled Water Slow Leak | THERMAL | 3 | 2–9 hours |
| THERM-003 | Cold Aisle Containment Breach | THERMAL | 8 | 15–240 min |
| THERM-004 | High Humidity Excursion | THERMAL | 5 | 1–7 hours (seasonal) |
| THERM-005 | Chilled Water Supply Temp Rise | THERMAL | 4 | 30–240 min |
| IT-001 | DDoS Network Flood | IT | 6 | 15–240 min |
| IT-002 | CPU Runaway | IT | 8 | 20–480 min |
| IT-003 | Network Brownout | IT | 10 | 5–360 min |
| ENV-001 | VESDA Fire Pre-Alarm | ENVIRONMENTAL | 3 | 5–30 min |
| ENV-002 | Unauthorized Physical Access | SECURITY | 5 | 15–45 min |
| ENV-003 | Catastrophic Water Leak | ENVIRONMENTAL | 1 | 5–20 min |
| CASC-001 | Heat Cascade Event | COMPOSITE | 2 | 4 hours |
| CASC-002 | Power-Cooling Cascade | COMPOSITE | 1 | 2 hours |

#### Dataset Outputs

| File | Format | Description |
|---|---|---|
| `dc_sim_full_dataset.parquet` | Parquet (snappy) | Full dataset, all 44 columns |
| `dc_sim_train.parquet` | Parquet | Training partition — 70% of non-test data |
| `dc_sim_val.parquet` | Parquet | Validation partition — 15% |
| `dc_sim_test.parquet` | Parquet | Temporal holdout — last 3 months (no overlap) |
| `dc_sim_anomaly_index.csv` | CSV | One row per injected anomaly event with timestamps, UUIDs |

---

### 2. datacenter-agent — OWL Backend

The core intelligence layer. A high-performance async Python service built on FastAPI.

#### Detection Pipeline
1. **Parquet Streamer** (`agent/streamer.py`) — Replays rows from the generated dataset at configurable speed (real-time, fast, or 10×). Supports runtime anomaly injection for testing.
2. **Rolling Buffer** (`agent/buffer.py`) — Maintains a FIFO deque of 180 snapshots (30 minutes). Provides `get_current_snapshot()`, `get_all_current_sensors()`, and `fill_level` metrics.
3. **Feature Engine** (`agent/features.py`) — Computes 8 derived features from the rolling buffer (e.g., UPS discharge rate, phase imbalance, network asymmetry) to create a 45-dimensional feature vector.
4. **Ensemble Detector** (`agent/detector.py`) — Combines Isolation Forest (point anomaly, 40% weight) and LSTM Autoencoder (sequence anomaly, 60% weight) scores via sigmoid normalization and weighted averaging.
5. **Alert Manager** (`agent/alert_manager.py`) — Implements a state machine: onset → active → resolved, with 60-second cooldown and 30 consecutive normal ticks required for resolution.
6. **Gemini Explainer** (`agent/gemini_explainer.py`) — On anomaly onset, sends sensor context to Gemini for natural language root cause analysis (what happened, why it matters, recommended actions).
7. **Event Store** (`agent/event_store.py`) — Async SQLite database (`aiosqlite`) storing all anomaly events, explanations, and sensor snapshots for historical queries and trend reporting.

#### RAG Pipeline
See [RAG Pipeline Architecture](#-rag-pipeline-architecture) section below.

#### PDF Report Engine
- **RCA Reports** — Per-incident PDF with anomaly metadata, contributing sensor readings, Gemini explanation, and severity classification.
- **Operations Summary Reports** — System-wide trend reports with moving averages across the last 100 sensor snapshots, broken down by subsystem (Power, Cooling, IT).
- Built with `reportlab` Platypus — grid-aligned layouts with professional styling.

---

### 3. frontend-react — Operations Console

A premium Cupertino-inspired operations dashboard built with Vite + React 19.

#### Design Language
- **Animated Mesh Background** — Multi-colored glowing radial circles that slowly rotate, providing visual depth beneath all panels.
- **Frosted Glass Panels** — `backdrop-filter: blur()` with high color-saturation and translucent 1px borders (glassmorphism).
- **iOS Segmented Control** — Pill-shaped tab navigation switching between Overview, Sensors, Alerts, and Simulation views.
- **Apple Color System** — iOS-certified hex values (`#0a84ff` blue, `#ff453a` red, `#ffd60a` yellow).
- **Typography** — Google Fonts "Outfit" with SF Pro fallbacks.

#### Tabs
| Tab | Components | Description |
|---|---|---|
| **Overview** | `DatacenterMap` + compact Alert Summary | SVG topology map with zone-based color severity (green → yellow → orange → red pulsing) |
| **Sensors** | `SensorGrid` | Sparkline grid with live Chart.js mini-charts, hover elevation animations |
| **Alerts** | `AlertPanel` | Full incident log with severity badges, Gemini explanations, and PDF download buttons |
| **Simulation** | `AnomalyInjector` | Preset anomaly triggers (DDoS, UPS failure, HVAC RPM drop) or custom sensor overrides |

#### OWL Chat Panel
- Fixed right sidebar (30% width, collapsible)
- Markdown rendering via `react-markdown`
- RAG source citation badges under each response
- Dynamic PDF report link injection (e.g., "Generate a cooling report" → inline download link)
- Spring micro-animations on new messages

---

## 🚀 Installation & Setup

### Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.10+ |
| Node.js | 18+ |
| npm | 9+ |

### Step 1 — Generate the Telemetry Dataset

```bash
cd DCSIM
pip install pandas numpy pyarrow

# Fast test fraction (~472K rows, ~55 days, covers 7+ anomaly types)
python generate_dataset.py --fraction 0.1

# Full 18-month dataset (~4.7M rows, ~20 min generation time)
# python generate_dataset.py --fraction 1.0
```

### Step 2 — Train the ML Models

```bash
cd ../datacenter-agent
pip install -r requirements.txt

# Prepare training data (filter normal rows, compute features, create sliding windows)
python training/prepare_dataset.py

# Train Isolation Forest (~30 seconds)
python training/train_isolation_forest.py

# Train LSTM Autoencoder (~5–10 minutes depending on GPU)
python training/train_lstm_autoencoder.py
```

> **Note:** Pre-trained model artifacts are included in `datacenter-agent/models/`. You can skip Step 2 if you don't need to retrain.

### Step 3 — Configure API Keys

Create a `.env` file in `datacenter-agent/`:

```env
GEMINI_API_KEY=your_gemini_api_key
OPENROUTE_API_KEY=your_openrouter_api_key    # Optional — fallback LLM
```

### Step 4 — Start the Backend

```bash
cd datacenter-agent

# Real-time mode (10 seconds per tick)
python main.py

# Fast mode (no delay between ticks)
python main.py --fast

# 10× speed (1 second per tick)
python main.py --speed 10

# Custom port
python main.py --port 3000

# With MCP server enabled
python main.py --mcp
```

On startup, the system will:
1. Load trained ML models (IF + LSTM)
2. Initialize SQLite database
3. Initialize ChromaDB and run self-healing if dimension mismatches are detected
4. Index knowledge documents (anomaly catalog, procedures, sensor schemas)
5. Start the FastAPI server on `http://localhost:8000`
6. Begin streaming telemetry and processing anomaly detection

### Step 5 — Launch the Frontend

```bash
cd ../frontend-react
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## 📡 API Reference

Base URL: `http://localhost:8000`

### REST Endpoints

| Endpoint | Method | Description | Parameters |
|---|---|---|---|
| `/api/status/` | GET | System health, agent state, WebSocket client count | — |
| `/api/sensors/current` | GET | Latest sensor readings from rolling buffer | — |
| `/api/sensors/history` | GET | Historical sensor snapshots | `start`, `end` (ISO), `limit` |
| `/api/alerts/` | GET | List recent anomaly events | `limit` (1–100), `subsystem` |
| `/api/alerts/active` | GET | Currently active (unresolved) alerts | — |
| `/api/alerts/stats` | GET | Aggregated anomaly statistics | — |
| `/api/alerts/history` | GET | Events within a time range | `start`, `end` (ISO), `subsystem` |
| `/api/alerts/{event_id}` | GET | Specific event by UUID | — |
| `/api/alerts/{event_id}/report` | GET | Download RCA PDF for a specific event | — |
| `/api/alerts/reports/summary` | GET | Download Operations Summary PDF | `subsystem` (optional) |
| `/api/chat/` | POST | Send message to OWL chatbot | `{"message": "..."}` |
| `/api/injection/` | POST | Inject test anomaly into stream | `{"sensor_name": "...", "value": 0.0, "duration_ticks": 10}` |

### WebSocket

| Endpoint | Protocol | Description |
|---|---|---|
| `/ws/live` | WebSocket | Real-time sensor snapshots + alert broadcasts (10s interval) |

**WebSocket message types:**
- `sensor_update` — Full sensor snapshot with all 37 sensor values
- `alert_onset` — New anomaly detected (includes Gemini explanation)
- `alert_update` — Severity escalation or status change
- `alert_resolved` — Anomaly resolved after 30 consecutive normal ticks

---

## 🧠 RAG Pipeline Architecture

The Hybrid RAG (Retrieval-Augmented Generation) pipeline powers OWL's chatbot intelligence.

### ChromaDB Collections

| Collection | Content | Source |
|---|---|---|
| `anomaly_events` | Detected anomalies + Gemini explanations | Runtime (grows over time) |
| `sensor_docs` | 37 sensor schemas with units, ranges, thresholds | `knowledge/sensor_schemas.md` |
| `datacenter_rules` | 18 anomaly definitions + physical correlation rules | `knowledge/anomaly_catalog.md` |
| `procedures` | Step-by-step remediation per anomaly type | `knowledge/procedures.md` |

### Pipeline Stages

1. **Query Router** (`rag/query_router.py`) — Classifies user intent (`sensor_query`, `anomaly_query`, `procedure_query`, `status_query`, `history_query`) using keyword heuristics with LLM fallback via OpenRouter. Routes queries to the most relevant collection(s).

2. **Hybrid Search** (`rag/knowledge_store.py`) — Combines:
   - **Vector search**: Cosine similarity via Gemini `text-embedding-004` embeddings
   - **Keyword search**: Regex-based exact matching with stop-word stripping

3. **Combined Re-Ranker** (`rag/reranker.py`) — Two-stage re-ranking:
   - `RecencyReRanker` — Boosts recent anomaly events in timeline-sensitive queries
   - `LLMReRanker` — Uses Gemini/OpenRouter to verify semantic relevance on top 8 candidates

4. **SQL Context Fusion** (`rag/retriever.py`) — Augments vector results with live SQLite queries:
   - Recent event history (last N events)
   - Moving average statistics across sensor channels
   - Subsystem-specific trend data

5. **Context Window Manager** — Prioritizes results by relevance and fits within a configurable token budget (default 4000 tokens). Truncates intelligently to maximize context density.

### Self-Healing Vector Database

If the embedding model changes (e.g., Gemini API returns 404, falling back to local embeddings with different dimensions), the system automatically:
1. Detects dimension mismatch on startup
2. Purges stale ChromaDB collections
3. Re-indexes all knowledge documents with the current active embedding model

### Chunking Strategies

| Strategy | Target Documents | Method |
|---|---|---|
| `MarkdownSectionChunker` | General docs | Splits on `##`/`###` headers with configurable overlap |
| `SensorSchemaChunker` | Sensor schemas | One chunk per sensor definition |
| `ProcedureChunker` | Procedures | One chunk per anomaly remediation block |
| `RecursiveCharacterChunker` | Fallback | Splits by paragraphs → sentences → characters |
| `EventChunker` | Runtime events | Formats anomaly events for embedding |

---

## 🔍 Anomaly Detection Engine

### Model Architecture

| Model | Type | Input | Output |
|---|---|---|---|
| **Isolation Forest** | Unsupervised outlier detector | 45-dim feature vector (single snapshot) | Anomaly score (−1 to +1) |
| **LSTM Autoencoder** | Sequence anomaly detector | 60-step window (10 min) × 45 features | Reconstruction error (MSE) |

### Ensemble Decision

```
confidence = 0.4 × sigmoid(IF_score) + 0.6 × sigmoid(LSTM_MSE - threshold)
```

An alert fires when:
- `confidence > 0.55` (configurable)
- `predicted_severity >= 1`

### Severity Classification

| Level | Name | Criteria |
|---|---|---|
| 0 | Pre-anomaly | Within warning window (precursor drift detected) |
| 1 | Warning | Confidence 0.55–0.70, minor deviations |
| 2 | Critical | Confidence 0.70–0.85, significant deviations |
| 3 | Emergency | Confidence > 0.85, cascading or critical infrastructure failure |

### Alert State Machine

```
Normal → (confidence > threshold) → Onset → Active → (30 normal ticks) → Resolved
                                       ↑                    |
                                       └── 60s cooldown ────┘ (prevents re-triggering)
```

---

## 📊 Data Schema Reference

### Sensor Columns (37 channels)

#### Power (10 sensors)
| Column | Unit | Normal Range | Description |
|---|---|---|---|
| `pwr_utility_voltage_v` | V | ~400V | Grid voltage |
| `pwr_ats_state_mode` | enum | 0 | ATS state (0=grid, 1=transfer, 2=battery) |
| `pwr_ups_load_pct` | % | 30–70% | UPS load percentage |
| `pwr_ups_battery_soc` | % | 95–100% | Battery state of charge |
| `pwr_ups_runtime_remaining_min` | min | >30 min | Estimated battery runtime |
| `pwr_rack_draw_kw` | kW | 2.5–8.0 | Per-rack power draw |
| `pwr_total_facility_kw` | kW | varies | Total facility consumption |
| `pwr_pdu_phase_a_current_a` | A | balanced | PDU Phase A current |
| `pwr_pdu_phase_b_current_a` | A | balanced | PDU Phase B current |
| `pwr_pdu_phase_c_current_a` | A | balanced | PDU Phase C current |

#### Thermal (9 sensors)
| Column | Unit | Normal Range | Description |
|---|---|---|---|
| `env_cold_aisle_temp_c` | °C | 18–22°C | Cold aisle temperature |
| `env_hot_aisle_temp_c` | °C | 30–38°C | Hot aisle temperature |
| `env_ambient_humidity_pct` | % | 40–60% | Ambient humidity |
| `env_dew_point_c` | °C | <15°C | Dew point temperature |
| `mech_crac_fan_speed_rpm` | RPM | 2800–3200 | CRAC fan speed |
| `mech_chilled_water_flow_gpm` | GPM | 80–120 | CHW flow rate |
| `mech_chw_supply_temp_c` | °C | 7–9°C | CHW supply temperature |
| `mech_chw_return_temp_c` | °C | 13–17°C | CHW return temperature |
| `mech_chw_delta_t_c` | °C | 6–8°C | CHW temperature differential |

#### Environmental Safety (5 sensors)
| Column | Unit | Normal | Description |
|---|---|---|---|
| `env_leak_detection_zone_a` | binary | 0 | Leak sensor Zone A |
| `env_leak_detection_zone_b` | binary | 0 | Leak sensor Zone B |
| `env_vesda_smoke_ppm` | ppm | <0.5 | VESDA smoke detector |
| `env_door_contact_mez` | binary | 0 | Mezzanine door contact |
| `env_door_contact_whitespace` | binary | 0 | Whitespace door contact |

#### IT Infrastructure (5 sensors)
| Column | Unit | Normal Range | Description |
|---|---|---|---|
| `it_cpu_utilization_pct` | % | 20–70% (diurnal) | CPU utilization |
| `it_network_ingress_mbps` | Mbps | varies | Network ingress |
| `it_network_egress_mbps` | Mbps | 60–90% of ingress | Network egress |
| `it_network_packet_loss_pct` | % | <0.1% | Packet loss |
| `it_storage_io_mbps` | Mbps | varies | Storage I/O throughput |

### Derived Features (8 channels)

| Feature | What It Detects | Computation |
|---|---|---|
| `feat_cpu_vs_diurnal_delta` | CPU runaway / abnormal load | CPU − expected diurnal profile |
| `feat_ups_discharge_rate` | Battery degradation trend | 10-sample rolling slope of SoC |
| `feat_chw_delta_t` | Cooling leaks / bypass failure | Return − supply temperature |
| `feat_dew_point_margin` | Condensation risk | Cold aisle temp − dew point |
| `feat_phase_imbalance_pct` | PDU branch failure | Max phase deviation % |
| `feat_network_asymmetry` | DDoS / data exfiltration | Egress / ingress ratio |
| `feat_rack_draw_per_cpu` | Decoupled power anomaly | Rack draw / CPU% |
| `feat_cold_aisle_trend_5m` | Thermal drift | 30-sample rolling slope |

### Physical Correlation Rules (Enforced in Simulation)

| Rule | Description | Detection Implication |
|---|---|---|
| **N-1** | Every +1 kW rack draw → +0.4°C hot aisle temp (20–40s lag) | Thermal anomaly if correlation breaks |
| **N-2** | Rack draw = 2.5 + 0.08 × CPU% (linear) | Deviation signals power fault |
| **N-3** | CHW delta-T must be 6–8°C | Collapse = leak; spike = bypass failure |
| **N-4** | Dew point must stay ≥5°C below cold aisle temp | Breach = condensation risk |
| **N-5** | Battery discharge rate ∝ UPS load | Faster rate = degradation |
| **N-6** | PDU phase currents balanced within 10% | Imbalance = branch failure |
| **N-7** | Network egress = 60–90% of ingress | Asymmetry = DDoS or exfiltration |

---

## ⚙️ Configuration Reference

All settings are centralized in `datacenter-agent/config/settings.py`:

### Simulation & Streaming

| Setting | Default | Description |
|---|---|---|
| `STEP_SECONDS` | 10 | Simulation timestep (seconds) |
| `BUFFER_SIZE` | 180 | Rolling buffer depth (30 min at 10s intervals) |
| `STREAM_SPEED_MULTIPLIER` | 1.0 | 1.0 = real-time, 0 = as fast as possible |

### Model Parameters

| Setting | Default | Description |
|---|---|---|
| `IF_N_ESTIMATORS` | 200 | Isolation Forest tree count |
| `IF_CONTAMINATION` | 0.05 | Expected anomaly fraction in training |
| `LSTM_WINDOW_SIZE` | 60 | Sliding window — 60 steps = 10 minutes |
| `LSTM_ENCODING_DIM` | 16 | Autoencoder bottleneck dimension |
| `LSTM_EPOCHS` | 50 | Training epochs |
| `LSTM_BATCH_SIZE` | 256 | Training batch size |

### Detection Thresholds

| Setting | Default | Description |
|---|---|---|
| `ANOMALY_CONFIDENCE_THRESHOLD` | 0.55 | Minimum confidence to trigger alert |
| `SEVERITY_ALERT_THRESHOLD` | 1 | Minimum severity to fire notification |
| `ENSEMBLE_WEIGHT_IF` | 0.4 | Isolation Forest ensemble weight |
| `ENSEMBLE_WEIGHT_LSTM` | 0.6 | LSTM Autoencoder ensemble weight |

### Alert Management

| Setting | Default | Description |
|---|---|---|
| `ALERT_COOLDOWN_SECONDS` | 60 | Min seconds between alerts for same type |
| `ALERT_RESOLUTION_WINDOW` | 30 | Consecutive normal ticks before resolving |

### RAG & Embeddings

| Setting | Default | Description |
|---|---|---|
| `GEMINI_EMBEDDING_MODEL` | text-embedding-004 | Embedding model for ChromaDB |
| `RAG_CHUNK_SIZE` | 500 | Max tokens per chunk |
| `RAG_TOP_K` | 5 | Number of results per query |

### API Server

| Setting | Default | Description |
|---|---|---|
| `API_HOST` | 0.0.0.0 | Bind address |
| `API_PORT` | 8000 | Server port |
| `CORS_ORIGINS` | ["*"] | Allowed CORS origins |
| `GEMINI_TEMPERATURE` | 0.3 | LLM temperature (low for factual responses) |

---

## 🔌 MCP Server

The system exposes a Model Context Protocol server for integration with MCP-compatible clients (e.g., Claude, Cursor).

### Tools (9)

| Tool | Description |
|---|---|
| `get_current_sensors` | Latest snapshot of all 37 sensors |
| `get_sensor_history` | Time-series data for a specific sensor |
| `get_system_status` | Agent state, tick count, model status |
| `get_active_alerts` | Currently unresolved anomalies |
| `get_anomaly_history` | Historical events filtered by time/subsystem |
| `get_alert_details` | Full details of a specific event by UUID |
| `get_anomaly_stats` | Aggregated counts by type/subsystem |
| `search_knowledge` | RAG vector search across knowledge base |
| `ask_chatbot` | Full RAG + Gemini conversational response |

### Resources (3)

| URI | Description |
|---|---|
| `dc://sensors/current` | Current sensor readings |
| `dc://alerts/active` | Active alert list |
| `dc://status` | System health status |

Start with MCP: `python main.py --mcp`

---

## 🛠️ Usage Guide

### Chatbot Commands

The OWL chatbot (accessible via the right sidebar) supports natural language queries:

| Query Type | Example | Data Source |
|---|---|---|
| Current status | *"What's happening right now?"* | Rolling buffer + Alert Manager |
| Sensor readings | *"What's the cold aisle temperature?"* | Rolling buffer |
| Alert investigation | *"Tell me about the UPS battery anomaly"* | Event Store + RAG |
| Historical trends | *"How many power anomalies this week?"* | SQLite aggregation |
| Remediation advice | *"How do I fix a CRAC fan failure?"* | RAG → procedures.md |
| Report generation | *"Generate a cooling trend report"* | PDF engine → download link |
| Cross-system analysis | *"Is the UPS load affecting cooling?"* | SQL context fusion |

### Generating PDF Reports

**Via Chatbot:**
Ask OWL: *"Generate a summary PDF report for the power system"* — OWL will inject a clickable download link into the chat response.

**Via Alerts Panel:**
Click the `⬇ Download PDF Report` button on any expanded alert card to download a Root Cause Analysis PDF.

**Via API:**
```bash
# Operations Summary (all subsystems)
curl http://localhost:8000/api/alerts/reports/summary -o report.pdf

# Subsystem-specific summary
curl "http://localhost:8000/api/alerts/reports/summary?subsystem=cooling" -o cooling_report.pdf

# Specific incident RCA
curl http://localhost:8000/api/alerts/{event_id}/report -o rca_report.pdf
```

### Anomaly Injection (Testing)

Use the **Simulation** tab or the API to inject test anomalies:

```bash
# Inject a voltage drop for 10 ticks
curl -X POST http://localhost:8000/api/injection/ \
  -H "Content-Type: application/json" \
  -d '{"sensor_name": "pwr_utility_voltage_v", "value": 350.0, "duration_ticks": 10}'
```

---

## 🔑 Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GEMINI_API_KEY` | **Yes** | Google Gemini API key for LLM + embeddings |
| `OPENROUTE_API_KEY` | No | OpenRouter API key (fallback LLM for query routing) |
| `GEMINI_MODEL` | No | LLM model override (default: `owl-alpha`) |

---

## 🧰 Tech Stack

| Layer | Technologies |
|---|---|
| **Simulation** | Python, NumPy, Pandas, PyArrow |
| **ML Models** | PyTorch (LSTM-AE), scikit-learn (Isolation Forest), joblib |
| **Backend API** | FastAPI, Uvicorn, WebSockets, aiosqlite |
| **RAG** | ChromaDB, Gemini text-embedding-004, hybrid search |
| **LLM** | Google Gemini 3.1 Pro (via `google-genai`), OpenRouter (fallback) |
| **PDF Reports** | ReportLab (Platypus framework) |
| **MCP** | FastMCP (stdio transport) |
| **Frontend** | React 19, Vite 8, Chart.js, react-markdown |
| **Styling** | Vanilla CSS, Glassmorphism, iOS Cupertino design |

---

## 📈 AI Performance & Cost Evaluation

OWL tracks all Gemini API calls and ML inference in real-time via an in-memory `SystemMetrics` singleton (`datacenter-agent/metrics.py`). Metrics are exposed at `GET /api/status/` under the `"metrics"` key.

### What Is Tracked

| Metric | Granularity | Where Collected |
|---|---|---|
| Gemini `generate()` call count | Per caller (explainer, chatbot, reranker, router) | `gemini_client.py` |
| Prompt + completion token estimates | Per caller | `gemini_client.py` |
| Average API latency (ms) | Per caller | `gemini_client.py` |
| Estimated USD cost | Per caller + total | `metrics.py` |
| Embedding call count + token usage | Aggregated | `gemini_client.py` |
| Isolation Forest inference latency | Per tick (avg) | `agent/detector.py` |
| LSTM Autoencoder inference latency | Per tick (avg) | `agent/detector.py` |
| LLM calls per hour (rate) | System-wide | `metrics.py` |

### Sample Metrics Response

```json
"metrics": {
  "uptime_seconds": 3621,
  "llm_generate": {
    "explainer": {
      "calls": 12,
      "prompt_tokens": 14880,
      "completion_tokens": 3120,
      "avg_latency_ms": 1243.5,
      "errors": 0,
      "estimated_cost_usd": 0.000085
    },
    "chatbot": {
      "calls": 8,
      "prompt_tokens": 31200,
      "completion_tokens": 9400,
      "avg_latency_ms": 2180.1,
      "errors": 0,
      "estimated_cost_usd": 0.000208
    }
  },
  "llm_generate_total_calls": 23,
  "llm_calls_per_hour": 22.9,
  "embeddings": {
    "calls": 4,
    "total_tokens": 12400,
    "avg_latency_ms": 340.2,
    "estimated_cost_usd": 0.0000012
  },
  "ml_inference": {
    "isolation_forest": { "calls": 360, "avg_latency_ms": 0.38 },
    "lstm_autoencoder": { "calls": 301, "avg_latency_ms": 4.12 }
  },
  "total_estimated_cost_usd": 0.000294,
  "pricing_note": "Token counts are estimated (~4 chars/token). Costs based on Gemini 1.5 Pro pricing."
}
```

### Cost Design Decisions

- **Gemini is called only on anomaly onset** — not every 10-second tick. At realistic anomaly rates (~5 events/hour), this is ~5 Gemini calls/hour for the explainer.
- **The LLM re-ranker** applies only to the top 8 RAG candidates per chatbot query — not the full ChromaDB collection.
- **Embedding calls** are batched in groups of 100 (API limit) to minimise per-call network overhead.
- **Token counts** are estimated at ~4 chars/token. Real spend is verifiable via the Gemini API dashboard.

### Pricing Reference (Gemini 1.5 Pro, mid-2025)

| Call Type | Rate |
|---|---|
| Input tokens | $3.50 / 1M tokens |
| Output tokens | $10.50 / 1M tokens |
| Embedding tokens | $0.10 / 1M tokens |

---

## ⚖️ Ethical Constraints

> Full detail in [`ETHICS.md`](./ETHICS.md)

### 1. Human-in-the-Loop
OWL **never directly actuates infrastructure**. It has no write access to SCADA, BMS, or power systems. All remediation is performed by human operators who independently verify OWL's assessment. Gemini-generated explanations are explicitly labelled as AI-generated analysis.

### 2. Confidence Transparency
Every alert exposes its raw confidence score and individual model contributions (`if_score`, `lstm_score`). Operators are never shown a binary "danger / safe" label — they always see the uncertainty behind the decision. This is a direct countermeasure against **automation bias**.

### 3. Model Scope Limitation
OWL's models were trained on **synthetic DCSIM data only** and are not validated on real facility telemetry. The system is a research prototype. Any deployment to a real facility requires retraining on ≥3 months of real data and independent calibration by a certified facilities engineer.

### 4. Full Audit Trail
Every anomaly event, Gemini explanation, and alert state transition is persisted to `db/events.db` with a unique UUID, full sensor snapshot, and resolution timestamp. No alert can be silently dropped. PDF reports provide a paper trail for post-incident review.

### 5. Alarm Fatigue Mitigation
The confidence threshold (0.55), cooldown (60s), and resolution window (30 ticks) are specifically designed to prevent alert storms that cause operators to disable the system entirely.

### 6. Graceful Degradation
No failure in the AI layer crashes the system silently. Missing API key → template explanations. Gemini timeout → error logged, alert still fires. ChromaDB mismatch → self-healing re-index. LSTM missing → IF-only mode.

---

## 🗓️ Recent Updates

### v1.4 — AI Performance Metrics & Ethics (June 2026)

#### 📊 SystemMetrics Module (`metrics.py`)
- New in-memory metrics singleton tracking all Gemini API calls at runtime
- Tracks call count, estimated token usage, latency (ms), and USD cost **per caller** (explainer, chatbot, reranker, router)
- Tracks ML inference latency for Isolation Forest and LSTM Autoencoder per tick
- All metrics exposed under `GET /api/status/ → "metrics"` key
- Token estimates use ~4 chars/token; pricing based on Gemini 1.5 Pro mid-2025 rates

#### ⚖️ Ethics Documentation (`ETHICS.md`)
- New top-level `ETHICS.md` covering: human-in-the-loop design, confidence transparency, model scope limitations, audit trail, alarm fatigue mitigation, cost awareness, and failure mode graceful degradation

---

### v1.3 — Console Polish & Alert Management (June 2026)

#### 🔔 Alert History & Acknowledgement
- **Alert History tab** added to the Incident Log panel — displays all past incidents from the SQLite event store with event ID, subsystem, severity, and resolution timestamp.
- **Acknowledge** button available on both active alerts and historical records, marking events as resolved in the database.
- Alerts acknowledged from the History view are no longer re-surfaced on page reload.

#### 🌗 Light / Dark Theme System
- Full **dual-theme** support via CSS custom properties — toggle with the button in the top nav bar.
- **Dark mode** (default): deep navy/charcoal with high-contrast green/amber text, CRT-style glow on critical alerts.
- **Light mode**: warm off-white backgrounds, dark legible text, visible panel borders — all map zones, analytics charts, and sparklines adapt automatically.
- Fixed light-mode contrast issues where map zones and chart labels were previously unreadable.

#### 📄 PDF Incident Reports
- Markdown symbols (bold `**`, italic `*`, list items `-`) in Gemini explanations are now rendered as proper formatted paragraphs in the generated PDF.
- Incident timestamps are displayed in human-readable ISO format (`YYYY-MM-DD HH:MM:SS`) rather than raw Unix integers.

#### 💬 Chatbot Improvements
- Added blinking terminal cursor animation while awaiting a Gemini response.
- Fixed thumb-icon / rating buttons appearing before the response text was fully rendered.
- Typing indicator now correctly disappears only when the full response arrives.

#### 📊 Analytics Panel
- Chart colors now adapt to the active theme — dark-mode palettes use bright/vivid hues; light-mode uses muted, high-contrast alternatives.
- Fixed layout overflow on smaller viewport widths.

---

## 📄 License

Internal project — NSBM Green University, Department of Data Science.

---

<p align="center">
  <sub>Built with 🦉 by the OWL Team — NSBM Artificial Intelligence Association</sub>
</p>
