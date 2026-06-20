import React, { useState } from 'react';
import './AnomalyInjector.css';

const PRESETS = [
  { name: "🌪️ DDoS Attack (Ingress Spike)", sensor: "it_network_ingress_mbps", value: 9500, duration: 15, severity: "emergency" },
  { name: "🔋 UPS Battery Drop (Outage)", sensor: "pwr_ups_battery_soc", value: 8.5, duration: 20, severity: "critical" },
  { name: "❄️ HVAC/CRAC Failure (RPM Drop)", sensor: "mech_crac_fan_speed_rpm", value: 250, duration: 15, severity: "warning" },
  { name: "🔥 VESDA Smoke (Fire Alarm)", sensor: "sec_vesda_particle_count", value: 1500, duration: 10, severity: "emergency" },
  { name: "💧 Water Leak (Subsystem Zone 1)", sensor: "sec_water_leak_zone_1", value: 1.0, duration: 15, severity: "critical" },
  { name: "⚡ Utility Grid Failure (Voltage Drop)", sensor: "pwr_utility_voltage_v", value: 20, duration: 12, severity: "emergency" },
];

const SENSORS = [
  "pwr_utility_voltage_v",
  "pwr_ups_battery_soc",
  "pwr_ups_runtime_remaining_min",
  "pwr_pdu_phase_a_current_a",
  "pwr_pdu_phase_b_current_a",
  "pwr_pdu_phase_c_current_a",
  "env_cold_aisle_temp_c",
  "env_hot_aisle_temp_c",
  "env_ambient_humidity_pct",
  "mech_crac_fan_speed_rpm",
  "mech_chilled_water_flow_gpm",
  "it_cpu_utilization_pct",
  "it_network_ingress_mbps",
  "sec_vesda_particle_count",
  "sec_water_leak_zone_1",
  "sec_water_leak_zone_2"
];

export default function AnomalyInjector() {
  const [selectedSensor, setSelectedSensor] = useState(SENSORS[0]);
  const [injectValue, setInjectValue] = useState("");
  const [duration, setDuration] = useState(10);
  const [status, setStatus] = useState(null); // { type: 'success'|'error', msg: string }
  const [loading, setLoading] = useState(false);

  const handleInject = async (sensor, val, dur) => {
    const numericVal = parseFloat(val);
    const numericDur = parseInt(dur, 10);

    if (isNaN(numericVal)) {
      setStatus({ type: 'error', msg: 'Please enter a valid target value.' });
      return;
    }
    if (isNaN(numericDur) || numericDur <= 0) {
      setStatus({ type: 'error', msg: 'Duration must be a positive integer.' });
      return;
    }

    setLoading(true);
    setStatus(null);

    try {
      const response = await fetch("http://localhost:8000/api/inject/", {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          sensor_name: sensor,
          value: numericVal,
          duration_ticks: numericDur
        })
      });

      if (!response.ok) {
        const err = await response.json();
        throw new Error(err.detail || "Injection failed");
      }

      const resData = await response.json();
      setStatus({ 
        type: 'success', 
        msg: `✅ Injected: ${sensor} set to ${numericVal} for ${numericDur} ticks.` 
      });
      setInjectValue(""); // Reset form input
    } catch (e) {
      console.error(e);
      setStatus({ type: 'error', msg: `❌ Error: ${e.message}` });
    } finally {
      setLoading(false);
    }
  };

  return (
    <section className="panel panel-injector">
      <div className="panel-header">
        <h2>🛠️ ANOMALY SIMULATION CONTROL</h2>
      </div>
      <div className="panel-body injector-body">
        
        {/* Status Toast/Banner */}
        {status && (
          <div className={`status-banner ${status.type}`}>
            <span className="banner-text">{status.msg}</span>
            <button className="btn-close-banner" onClick={() => setStatus(null)}>&times;</button>
          </div>
        )}

        <div className="injector-grid">
          {/* Preset Column */}
          <div className="injector-section presets-section">
            <h3>Simulation Presets</h3>
            <p className="section-desc">Select a predefined anomaly to trigger instant alert propagation across the network.</p>
            <div className="presets-list">
              {PRESETS.map((preset, idx) => (
                <button
                  key={idx}
                  onClick={() => handleInject(preset.sensor, preset.value, preset.duration)}
                  disabled={loading}
                  className={`btn-preset severity-${preset.severity}`}
                >
                  <span className="preset-name">{preset.name}</span>
                  <span className="preset-meta">{preset.sensor} → {preset.value}</span>
                </button>
              ))}
            </div>
          </div>

          {/* Custom Form Column */}
          <div className="injector-section custom-section">
            <h3>Custom Anomaly Injector</h3>
            <p className="section-desc">Specify any individual telemetry channel to override with custom simulated payloads.</p>
            
            <div className="form-group-ios">
              <label>Target Telemetry Channel</label>
              <select 
                value={selectedSensor} 
                onChange={(e) => setSelectedSensor(e.target.value)}
                disabled={loading}
              >
                {SENSORS.map(s => (
                  <option key={s} value={s}>{s}</option>
                ))}
              </select>
            </div>

            <div className="form-row">
              <div className="form-group-ios flex-1">
                <label>Override Value</label>
                <input 
                  type="number" 
                  step="any"
                  value={injectValue}
                  onChange={(e) => setInjectValue(e.target.value)}
                  placeholder="e.g. 0.0"
                  disabled={loading}
                />
              </div>
              <div className="form-group-ios flex-1">
                <label>Duration (Ticks)</label>
                <input 
                  type="number" 
                  value={duration}
                  onChange={(e) => setDuration(e.target.value)}
                  min="1"
                  disabled={loading}
                />
              </div>
            </div>

            <button 
              className="btn-submit-inject"
              onClick={() => handleInject(selectedSensor, injectValue, duration)}
              disabled={loading || injectValue === ""}
            >
              {loading ? "Injecting Signals..." : "⚡ Broadcast Injection Signal"}
            </button>
          </div>
        </div>

      </div>
    </section>
  );
}
