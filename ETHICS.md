# 🦉 OWL — Ethical Constraints & Responsible AI Guidelines

> **Project**: OWL (Operations Watchdog & Liaison) — Tier III Datacenter AI Operations Platform  
> **Version**: v1.4  
> **Audience**: Operators, developers, and assignment evaluators  

---

## Overview

OWL is an AI-assisted operations tool, not an autonomous decision-making system. This document defines the ethical boundaries under which OWL is designed to operate and the constraints built into the system to prevent misuse or harm.

---

## 1. Human-in-the-Loop: OWL Recommends, Operators Decide

**Principle**: OWL never directly actuates physical infrastructure. It has no write access to SCADA, BMS, or power control systems.

| What OWL Does | What OWL Never Does |
|---|---|
| Detects anomalies and raises alerts | Remotely shut down servers or PDUs |
| Explains root causes in plain language | Override ATS switching decisions |
| Suggests remediation steps | Automatically trigger generator start/stop |
| Generates trend reports for review | Modify cooling setpoints |

All remediation is performed by human operators who independently verify OWL's assessment before acting. OWL's Gemini-generated explanation is explicitly labelled as *AI-generated analysis* in the UI and PDF reports — not a certified engineering diagnosis.

**Implementation**: The status API includes `"gemini_available": true/false` so the frontend can clearly indicate when responses are AI-generated versus rule-based fallback templates.

---

## 2. Transparency: Confidence Scores Are Always Visible

Operators are never shown just a binary "anomaly / normal" label. Every alert and WebSocket message includes:

```json
{
  "anomaly_id": "THERM-003",
  "severity": 2,
  "confidence": 0.74,
  "if_score": 0.68,
  "lstm_score": 0.78
}
```

This means:
- Operators can see *how certain* OWL is before acting
- Low-confidence alerts (0.55–0.65) should be treated as "investigate" rather than "act immediately"
- The individual model contributions (`if_score`, `lstm_score`) are exposed to help operators understand whether the signal is point-anomaly or sequence-based

**Why this matters**: Automation bias — the tendency to over-trust AI outputs — is a known risk in operations environments. Showing confidence alongside every decision is a direct countermeasure.

---

## 3. Model Scope Limitation: Trained on Synthetic Data

OWL's ML models (Isolation Forest + LSTM Autoencoder) were trained exclusively on **DCSIM-generated synthetic data** representing a single simulated Tier III facility in Sri Lanka. 

This means:

- **Models are not validated on real facility data** and should not be deployed in production environments without retraining on actual telemetry
- Sensor correlation rules (N-1 through N-7) were engineered to match DCSIM's physical model, not a real facility's calibrated sensors
- **Distribution shift is undetected**: if real sensor ranges differ from the simulation, the models will silently produce incorrect confidence scores with no built-in warning

**Mitigation in this project**: The system is used as a research and educational prototype only. Any deployment to a real facility would require:
1. Retraining on ≥3 months of real telemetry
2. Calibration of `ANOMALY_CONFIDENCE_THRESHOLD` against real false positive rates
3. Independent evaluation by a certified facilities engineer

---

## 4. Audit Trail: Every Decision Is Logged

All anomaly events, Gemini explanations, sensor snapshots, and alert state transitions are persisted to SQLite (`db/events.db`) with:
- A unique UUID per event
- The full sensor snapshot at time of detection
- The raw confidence score and per-model scores
- The Gemini explanation text (or fallback template if Gemini was unavailable)
- Resolution timestamp and duration

This means:
- **No alert can be silently dropped** — every trigger is on record
- Operators can audit why a specific alert fired by reviewing the contributing sensor values
- PDF RCA reports are generated from this store, providing a paper trail for post-incident review

**Privacy note**: Sensor data stored in `events.db` reveals operational patterns of the facility (load cycles, access hours, typical power draw). This file should be treated as operationally sensitive and not shared outside the operations team.

---

## 5. Alarm Fatigue Mitigation

Poorly configured alert systems cause operators to ignore or disable alerts — the very condition they are meant to prevent. OWL addresses this through:

| Mechanism | Setting | Purpose |
|---|---|---|
| Confidence threshold | `ANOMALY_CONFIDENCE_THRESHOLD = 0.55` | Filters out low-certainty noise |
| Alert cooldown | `ALERT_COOLDOWN_SECONDS = 60` | Prevents the same anomaly re-firing immediately |
| Resolution window | `ALERT_RESOLUTION_WINDOW = 30` | Requires sustained normality before clearing |
| Severity levels | 0–3 scale | Lets operators prioritize Emergency over Warning |

**Risk**: If `ANOMALY_CONFIDENCE_THRESHOLD` is lowered too aggressively (e.g. to 0.40), the system will generate significantly more false positives. Operators should monitor the `metrics.llm_generate.explainer.calls` count — a sudden spike indicates potential misconfiguration.

---

## 6. AI Cost Awareness

Every Gemini API call has a real financial cost. OWL tracks this at runtime via `GET /api/status/ → metrics`.

**Cost design decisions**:
- Gemini is called **only on anomaly onset** — not every 10-second tick. At normal operating speed with realistic anomaly rates, this is approximately 1–5 calls per hour, not hundreds.
- The LLM re-ranker in RAG is applied only to the top 8 candidates, not the entire ChromaDB collection.
- Embedding calls are batched in groups of 100 (API limit) to minimize per-call overhead.
- All costs are estimated and logged — operators can see total spend via the status endpoint.

**Pricing basis** (Gemini 1.5 Pro, mid-2025):
- Input tokens: $3.50 per 1M tokens
- Output tokens: $10.50 per 1M tokens
- Embedding tokens: $0.10 per 1M tokens

---

## 7. Failure Mode Graceful Degradation

OWL is designed to remain useful even when AI components fail:

| Component Failure | System Behaviour |
|---|---|
| `GEMINI_API_KEY` missing | Chatbot and explainer disabled; fallback template explanations used |
| Gemini API timeout/error | `GeminiExplainer` catches exception, uses template; alert still fires |
| ChromaDB dimension mismatch | Self-healing: collections purged and re-indexed automatically |
| LSTM model missing | Isolation Forest operates alone (IF-only mode) |
| Both ML models missing | System still streams and logs data; detection disabled with warning |

No failure in the AI layer causes the system to crash silently. Every failure path is logged at `ERROR` level with a human-readable message.

---

## 8. Limitations Summary

| Limitation | Impact | Mitigation |
|---|---|---|
| Synthetic training data | Models may underperform on real facilities | Clearly labelled as prototype; retraining required for production |
| No physical actuation | Cannot respond autonomously | Intentional — human-in-the-loop by design |
| Token cost estimates approximate | Actual API cost may differ by ±20% | Real costs visible in Gemini API dashboard |
| Single-facility model | No multi-site generalisation | Out of scope for this project |
| No model drift detection | Degraded performance is silent | Known limitation; monitoring recommended |
| English-only explanations | Non-English operators may struggle | Out of scope; noted for future work |

---

*This document should be reviewed whenever the detection thresholds, Gemini model, or operational scope of OWL changes.*

*Last updated: June 2026*
