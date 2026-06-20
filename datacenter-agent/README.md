# Datacenter Anomaly Detection Agent

Real-time anomaly detection for Tier III datacenter telemetry using an ensemble of **Isolation Forest + LSTM Autoencoder**, with **Gemini-powered explanations**, a **RAG-enhanced chatbot**, a **React dashboard** with light/dark themes, **alert history & acknowledgement**, and **PDF incident reports**.

---

## Architecture

```
DCSIM Simulation → Streamer → Rolling Buffer → Feature Engine → Ensemble Detector
                                                                       │
                                              ┌────────────────────────┼────────────────┐
                                              ▼                        ▼                ▼
                                         Event Store            Gemini Explainer    WebSocket Push
                                         (SQLite)              (NL warnings)       (to React frontend)
                                              │
                                              ▼
                                         ChromaDB (RAG)
                                              │
                                ┌───────────────┼───────────────┐
                                ▼               ▼               ▼
                           FastAPI          MCP Server       Gemini Chatbot
                           (REST/WS)       (9 tools)        (RAG-enhanced)
                                │
                                ▼
                           React Dashboard
                           (Map · Alerts + History · Analytics · Chatbot · PDF Reports)
```

---

## Quick Start

### 1. Prerequisites

- Python 3.11+
- Node.js 18+ (for the React frontend)
- DCSIM simulation data (`DCSIM/generate_dataset.py`)
- Google Gemini API key

### 2. Backend Setup

```bash
cd datacenter-agent

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Configure environment
copy .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### 3. Frontend Setup

```bash
cd ../frontend-react
npm install
```

### 4. Generate Training Data

```bash
cd DCSIM
python generate_dataset.py
cd ../datacenter-agent
```

### 5. Train Models

```bash
# Step 1: Prepare dataset (filter normal, compute features, create windows)
python training/prepare_dataset.py

# Step 2: Train Isolation Forest
python training/train_isolation_forest.py

# Step 3: Train LSTM Autoencoder
python training/train_lstm_autoencoder.py
```

### 6. Run

**Backend** (from `datacenter-agent/`):

```bash
# Real-time speed (10 s per tick)
python main.py

# Fast mode (no delay — useful for testing)
python main.py --fast

# 10× speed (1 s per tick)
python main.py --speed 10

# Custom API port
python main.py --port 3000

# With MCP server enabled
python main.py --mcp
```

**Frontend** (from `frontend-react/`):

```bash
npm run dev
# Opens at http://localhost:5173 by default
```

> The backend serves its own static fallback at `http://localhost:8000` if you prefer not to run the dev server.

---

## Project Structure

```
Agent/
├── DCSIM/                          # Simulation data generator
├── datacenter-agent/               # Python backend
│   ├── main.py                     # Entry point
│   ├── config/settings.py          # All configuration
│   ├── agent/                      # Core detection loop
│   │   ├── streamer.py             # Parquet row emitter
│   │   ├── buffer.py               # Rolling buffer (180 samples)
│   │   ├── features.py             # 45-feature computation
│   │   ├── detector.py             # Ensemble: IF + LSTM-AE
│   │   ├── alert_manager.py        # Alert state machine
│   │   ├── event_store.py          # SQLite event database
│   │   └── gemini_explainer.py     # Gemini NL explanations
│   ├── rag/                        # RAG pipeline
│   │   ├── embeddings.py           # Gemini text-embedding-004
│   │   ├── knowledge_store.py      # ChromaDB collections
│   │   ├── indexer.py              # Startup knowledge indexing
│   │   └── retriever.py            # Context retrieval for chatbot
│   ├── mcp_server/                 # MCP tool server
│   │   └── server.py               # 9 tools + 3 resources
│   ├── api/                        # FastAPI server
│   │   ├── server.py               # App factory
│   │   ├── websocket.py            # /ws/live real-time push
│   │   ├── gemini_chatbot.py       # RAG-enhanced chatbot
│   │   ├── reports.py              # PDF report generation
│   │   └── routes/                 # REST endpoints
│   ├── training/                   # Offline model training
│   ├── knowledge/                  # Static knowledge docs for RAG
│   └── db/                         # SQLite + ChromaDB (runtime)
└── frontend-react/                 # React dashboard
    ├── src/
    │   ├── App.jsx                 # Root component, global state
    │   ├── hooks/
    │   │   └── useWebSocket.js     # Real-time WebSocket + REST data layer
    │   └── components/
    │       ├── DatacenterMap.jsx   # Interactive zone map
    │       ├── AlertPanel.jsx      # Active alerts + history + acknowledgement
    │       ├── AnalyticsPanel.jsx  # Charts: severity, sensor trends, heatmap
    │       ├── Chatbot.jsx         # Terminal-style RAG chatbot
    │       ├── SensorGrid.jsx      # Live sensor metric cards
    │       └── AnomalyInjector.jsx # Manual anomaly injection tool
    └── public/
```

---

## Dashboard Features

### 🗺️ Datacenter Map
Interactive zone map rendered with dynamic colors:
- **Green** → Normal operation
- **Yellow** → Warning-level anomaly detected
- **Red** → Critical anomaly active

Zones include: Power, Cooling, Network, Compute, Storage — each updated in real-time via WebSocket.

### 🚨 Alert Panel — Active & History Views
Two-tab interface:

| Tab | Contents |
|---|---|
| **Active** | Live, unresolved alerts with severity badge, Gemini NL explanation, timestamp, and **Acknowledge** button |
| **History** | Full historical log of all past incidents from the SQLite store, with event ID, type, severity, resolution time, and retrospective acknowledge |

**Acknowledging** an alert marks it resolved in the database and removes it from the Active view. History remains permanent for audit trails.

### 📊 Analytics Panel
- **Severity Distribution** — Donut chart of INFO / WARNING / CRITICAL events
- **Alert Volume Over Time** — Bar chart grouped by day
- **Sensor Trend** — Multi-line time-series of key sensor readings
- **Anomaly Heatmap** — Subsystem × hour-of-day frequency grid

All charts adapt colors to the active theme (dark/light).

### 💬 Chatbot (RAG + Gemini)
Terminal-style conversational interface:
- Powered by **Gemini 2.5 Flash** with RAG context from ChromaDB
- Retrieves relevant sensor schemas, anomaly rules, remediation procedures, and past events
- Displays a blinking cursor while the response streams in
- Full conversation history preserved in the session

### 📄 PDF Incident Reports
Generate a professional PDF report for any alert:
- Click the **PDF** button on any alert card
- Report includes: event metadata, sensor readings at time of anomaly, Gemini explanation (markdown rendered as formatted paragraphs), and recommended remediation steps
- Timestamps are rendered in human-readable ISO format

### 🔦 Theme Switcher (Light / Dark)
Toggle between **Dark** (default) and **Light** mode using the button in the top navigation bar.
- Dark mode: Deep navy/charcoal backgrounds with high-contrast green/amber text
- Light mode: Warm off-white backgrounds with readable dark text and visible borders
- All charts, map zones, and panel elements adapt automatically via CSS custom properties

### ⚡ Anomaly Injector
Developer tool to manually inject synthetic anomalies:
- Choose subsystem (Power, Cooling, Network, Compute, Storage)
- Set severity level
- Immediately visible on the map and alert panel — useful for testing the detection pipeline end-to-end

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/ws/live` | WS | Real-time sensor + alert stream |
| `/api/alerts/` | GET | List all events (supports `?limit=`) |
| `/api/alerts/active` | GET | Active (unresolved) alerts only |
| `/api/alerts/stats` | GET | Aggregated statistics |
| `/api/alerts/{id}/acknowledge` | POST | Acknowledge / resolve an alert |
| `/api/sensors/current` | GET | Latest sensor readings |
| `/api/sensors/history` | GET | Time-series data |
| `/api/chat/` | POST | Chatbot (Gemini + RAG) |
| `/api/reports/{id}` | GET | Download PDF report for an alert |
| `/api/status/` | GET | System health |

---

## Detection Engine

| Component | Algorithm | Role |
|---|---|---|
| Isolation Forest | Unsupervised tree ensemble | Point anomaly score on 45-feature vector |
| LSTM Autoencoder | Sequence-to-sequence neural net | Reconstruction error on 60-step (10 min) windows |
| Ensemble | Weighted combination | IF 40% + LSTM 60% → final confidence score |

Alert is triggered when ensemble confidence ≥ `ANOMALY_CONFIDENCE_THRESHOLD` (default 0.55).

---

## RAG Pipeline (ChromaDB)

Four collections indexed at startup:

| Collection | Contents |
|---|---|
| `anomaly_events` | Detected events + Gemini explanations (grows at runtime) |
| `sensor_docs` | 37 sensor schemas with units and normal ranges |
| `datacenter_rules` | 18 anomaly types + physical correlation rules |
| `procedures` | Step-by-step remediation procedures per anomaly type |

---

## MCP Server

Exposes **9 tools** via Model Context Protocol (enable with `--mcp`):

- `get_current_sensors` — latest readings for all sensors
- `get_sensor_history` — time-series for a given sensor
- `get_system_status` — overall health summary
- `get_active_alerts` — all unresolved alerts
- `get_anomaly_history` — past events with filters
- `get_alert_details` — full record for a single alert ID
- `get_anomaly_stats` — aggregated statistics
- `search_knowledge` — RAG vector search over all collections
- `ask_chatbot` — full RAG + Gemini response

Plus 3 resources: `dc://sensors/current`, `dc://alerts/active`, `dc://status`

---

## Configuration

All settings in `config/settings.py`:

| Setting | Default | Description |
|---|---|---|
| `BUFFER_SIZE` | 180 | Rolling buffer depth (30 min @ 10 s ticks) |
| `LSTM_WINDOW_SIZE` | 60 | LSTM input window (10 min) |
| `ANOMALY_CONFIDENCE_THRESHOLD` | 0.55 | Min confidence to trigger alert |
| `ENSEMBLE_WEIGHT_IF` | 0.4 | Isolation Forest weight |
| `ENSEMBLE_WEIGHT_LSTM` | 0.6 | LSTM Autoencoder weight |
| `RAG_TOP_K` | 5 | Number of RAG results per chatbot query |
| `GEMINI_MODEL` | `gemini-2.5-flash` | LLM for explanations + chatbot |

---

## Environment Variables (`.env`)

```env
GEMINI_API_KEY=your_key_here
```

---

## Running Tests

```bash
cd datacenter-agent
python -m pytest tests/ -v
```

---

## License

Internal project — not for distribution.
