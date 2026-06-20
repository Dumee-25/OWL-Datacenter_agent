import React, { useState, useEffect, useMemo } from 'react';
import { Line } from 'react-chartjs-2';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend
} from 'chart.js';
import './AnalyticsPanel.css';

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend
);

// All 29 telemetry sensors
const SENSOR_CHANNELS = [
  "pwr_utility_voltage_v",
  "pwr_ats_state_mode",
  "pwr_ups_load_pct",
  "pwr_ups_battery_soc",
  "pwr_ups_runtime_remaining_min",
  "pwr_rack_draw_kw",
  "pwr_total_facility_kw",
  "pwr_pdu_phase_a_current_a",
  "pwr_pdu_phase_b_current_a",
  "pwr_pdu_phase_c_current_a",
  "env_cold_aisle_temp_c",
  "env_hot_aisle_temp_c",
  "env_ambient_humidity_pct",
  "env_dew_point_c",
  "mech_crac_fan_speed_rpm",
  "mech_chilled_water_flow_gpm",
  "mech_chw_supply_temp_c",
  "mech_chw_return_temp_c",
  "mech_chw_delta_t_c",
  "env_leak_detection_zone_a",
  "env_leak_detection_zone_b",
  "env_vesda_smoke_ppm",
  "env_door_contact_mez",
  "env_door_contact_whitespace",
  "it_cpu_utilization_pct",
  "it_network_ingress_mbps",
  "it_network_egress_mbps",
  "it_network_packet_loss_pct",
  "it_storage_io_mbps"
];

// Presets for correlation analysis
const PRESETS = {
  power_thermal: {
    name: "Power vs Thermal (N-1)",
    sensor1: "pwr_rack_draw_kw",
    sensor2: "env_hot_aisle_temp_c"
  },
  cpu_power: {
    name: "CPU vs Rack Draw (N-2)",
    sensor1: "it_cpu_utilization_pct",
    sensor2: "pwr_rack_draw_kw"
  },
  net_ingress_egress: {
    name: "Ingress vs Egress (N-7)",
    sensor1: "it_network_ingress_mbps",
    sensor2: "it_network_egress_mbps"
  }
};

// Pearson Correlation Coefficient calculation helper
function getPearsonCorrelation(x, y) {
  const n = Math.min(x.length, y.length);
  if (n === 0) return 0;
  
  let sum_x = 0;
  let sum_y = 0;
  let sum_xy = 0;
  let sum_x2 = 0;
  let sum_y2 = 0;

  for (let i = 0; i < n; i++) {
    const xi = x[i];
    const yi = y[i];
    sum_x += xi;
    sum_y += yi;
    sum_xy += xi * yi;
    sum_x2 += xi * xi;
    sum_y2 += yi * yi;
  }

  const num = (n * sum_xy) - (sum_x * sum_y);
  const den = Math.sqrt((n * sum_x2 - sum_x * sum_x) * (n * sum_y2 - sum_y * sum_y));

  if (den === 0) return 0;
  return num / den;
}

export default function AnalyticsPanel({ currentTimestamp }) {
  const [sensor1, setSensor1] = useState(PRESETS.power_thermal.sensor1);
  const [sensor2, setSensor2] = useState(PRESETS.power_thermal.sensor2);
  const [timeRange, setTimeRange] = useState(30); // minutes
  const [historyData, setHistoryData] = useState([]);
  const [isLoading, setIsLoading] = useState(false);

  // Fetch historical sensor snapshots
  useEffect(() => {
    if (!currentTimestamp) return;

    let isSubscribed = true;
    const fetchHistory = async () => {
      setIsLoading(true);
      try {
        const end = new Date(currentTimestamp);
        const start = new Date(end.getTime() - timeRange * 60 * 1000);
        
        const res = await fetch(
          `http://localhost:8000/api/sensors/history?start=${start.toISOString()}&end=${end.toISOString()}&limit=500`
        );
        if (!res.ok) throw new Error("Failed to fetch historical snapshots");
        
        const data = await res.json();
        if (isSubscribed && data.snapshots) {
          setHistoryData(data.snapshots);
        }
      } catch (e) {
        console.error("Error loading analytics history:", e);
      } finally {
        if (isSubscribed) setIsLoading(false);
      }
    };

    fetchHistory();

    return () => {
      isSubscribed = false;
    };
  }, [currentTimestamp, timeRange]);

  // Extract arrays for correlation analysis
  const xData = useMemo(() => historyData.map(d => d[sensor1] || 0), [historyData, sensor1]);
  const yData = useMemo(() => historyData.map(d => d[sensor2] || 0), [historyData, sensor2]);
  const labels = useMemo(() => historyData.map(d => {
    const date = new Date(d.timestamp_utc);
    return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  }), [historyData]);

  // Pearson coefficient calculation
  const correlation = useMemo(() => {
    if (xData.length < 2) return 0;
    return getPearsonCorrelation(xData, yData);
  }, [xData, yData]);

  const correlationLabel = useMemo(() => {
    const r = Math.abs(correlation);
    if (r > 0.8) return { text: "Strong Correlation", color: "var(--red)" };
    if (r > 0.5) return { text: "Moderate Correlation", color: "var(--orange)" };
    if (r > 0.2) return { text: "Weak Correlation", color: "var(--yellow)" };
    return { text: "No Correlation", color: "var(--text-muted)" };
  }, [correlation]);

  // Apply preset choices
  const applyPreset = (presetKey) => {
    const preset = PRESETS[presetKey];
    if (preset) {
      setSensor1(preset.sensor1);
      setSensor2(preset.sensor2);
    }
  };

  // Dynamic line colors matching retro theme
  const theme = document.documentElement.getAttribute('data-theme') || 'dark';
  const color1 = theme === 'dark' ? 'rgba(0, 255, 204, 0.85)' : 'rgba(0, 128, 102, 0.85)';
  const bg1 = theme === 'dark' ? 'rgba(0, 255, 204, 0.08)' : 'rgba(0, 128, 102, 0.08)';
  const color2 = theme === 'dark' ? 'rgba(57, 255, 20, 0.85)' : 'rgba(26, 138, 16, 0.85)';
  const bg2 = theme === 'dark' ? 'rgba(57, 255, 20, 0.08)' : 'rgba(26, 138, 16, 0.08)';

  // Chart configuration with dual Y-axes
  const chartData = {
    labels,
    datasets: [
      {
        label: sensor1,
        data: xData,
        borderColor: color1,
        backgroundColor: bg1,
        yAxisID: 'y1',
        tension: 0.15,
        pointRadius: 0
      },
      {
        label: sensor2,
        data: yData,
        borderColor: color2,
        backgroundColor: bg2,
        yAxisID: 'y2',
        tension: 0.15,
        pointRadius: 0
      }
    ]
  };

  const chartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: {
        position: 'top',
        labels: {
          color: 'var(--text-primary)',
          font: { family: 'var(--font-ui)', size: 10 }
        }
      },
      tooltip: {
        mode: 'index',
        intersect: false,
        backgroundColor: 'var(--bg-secondary)',
        titleColor: 'var(--text-primary)',
        bodyColor: 'var(--text-secondary)',
        borderWidth: 1,
        borderColor: 'var(--border)'
      }
    },
    scales: {
      x: {
        grid: { color: 'var(--border)' },
        ticks: {
          color: 'var(--text-secondary)',
          maxTicksLimit: 8,
          font: { family: 'var(--font-mono)', size: 9 }
        }
      },
      y1: {
        type: 'linear',
        display: true,
        position: 'left',
        grid: { color: 'var(--border)' },
        ticks: {
          color: color1,
          font: { family: 'var(--font-mono)', size: 9 }
        }
      },
      y2: {
        type: 'linear',
        display: true,
        position: 'right',
        grid: { drawOnChartArea: false },
        ticks: {
          color: color2,
          font: { family: 'var(--font-mono)', size: 9 }
        }
      }
    }
  };

  return (
    <section className="panel panel-analytics" id="analyticsPanel">
      <div className="panel-header">
        <h2>📊 SENSOR CORRELATION ANALYTICS</h2>
        <div className="analytics-time-controls">
          <select value={timeRange} onChange={(e) => setTimeRange(Number(e.target.value))}>
            <option value={5}>Last 5 Min</option>
            <option value={15}>Last 15 Min</option>
            <option value={30}>Last 30 Min</option>
            <option value={60}>Last 1 Hour</option>
          </select>
        </div>
      </div>
      <div className="panel-body analytics-body">
        {/* Presets and selector controls */}
        <div className="analytics-controls">
          <div className="preset-selector">
            <span className="control-label">Quick Presets:</span>
            <div className="preset-buttons">
              {Object.keys(PRESETS).map(key => (
                <button 
                  key={key} 
                  className={`btn-preset ${sensor1 === PRESETS[key].sensor1 && sensor2 === PRESETS[key].sensor2 ? 'active' : ''}`}
                  onClick={() => applyPreset(key)}
                >
                  {PRESETS[key].name}
                </button>
              ))}
            </div>
          </div>

          <div className="custom-selector">
            <div className="sensor-selector-group">
              <span className="control-label">Sensor 1 (Left Y-Axis):</span>
              <select value={sensor1} onChange={(e) => setSensor1(e.target.value)}>
                {SENSOR_CHANNELS.map(ch => (
                  <option key={ch} value={ch} disabled={ch === sensor2}>{ch}</option>
                ))}
              </select>
            </div>
            
            <div className="sensor-selector-group">
              <span className="control-label">Sensor 2 (Right Y-Axis):</span>
              <select value={sensor2} onChange={(e) => setSensor2(e.target.value)}>
                {SENSOR_CHANNELS.map(ch => (
                  <option key={ch} value={ch} disabled={ch === sensor1}>{ch}</option>
                ))}
              </select>
            </div>
          </div>
        </div>

        {/* Statistical readout */}
        <div className="analytics-stats-row">
          <div className="stat-card">
            <span className="stat-label">Pearson r Coefficient</span>
            <span className="stat-value font-mono">{correlation.toFixed(4)}</span>
          </div>
          <div className="stat-card">
            <span className="stat-label">Correlation Strength</span>
            <span className="stat-value" style={{ color: correlationLabel.color }}>
              {correlationLabel.text}
            </span>
          </div>
          <div className="stat-card">
            <span className="stat-label">Samples Analyzed</span>
            <span className="stat-value font-mono">{historyData.length}</span>
          </div>
        </div>

        {/* Time-series Dual Graph */}
        <div className="chart-container">
          {isLoading ? (
            <div className="chart-loading">Loading historical telemetry...</div>
          ) : historyData.length === 0 ? (
            <div className="chart-loading">No snapshots available. Ensure the simulation is running.</div>
          ) : (
            <Line data={chartData} options={chartOptions} />
          )}
        </div>
      </div>
    </section>
  );
}
