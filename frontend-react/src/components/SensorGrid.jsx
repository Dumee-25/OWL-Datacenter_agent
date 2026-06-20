import React, { useEffect, useRef } from 'react';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Tooltip,
} from 'chart.js';
import { Line } from 'react-chartjs-2';
import './SensorGrid.css';

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Tooltip
);

const DISPLAY_SENSORS = [
  { key: "pwr_utility_voltage_v", label: "Utility Voltage", unit: "V", decimals: 1 },
  { key: "pwr_ups_battery_soc", label: "UPS Battery SOC", unit: "%", decimals: 1 },
  { key: "env_cold_aisle_temp_c", label: "Cold Aisle Temp", unit: "°C", decimals: 2 },
  { key: "env_hot_aisle_temp_c", label: "Hot Aisle Temp", unit: "°C", decimals: 2 },
  { key: "mech_crac_fan_speed_rpm", label: "CRAC Fan Speed", unit: "RPM", decimals: 0 },
  { key: "mech_chilled_water_flow_gpm", label: "Chilled Water", unit: "GPM", decimals: 1 },
  { key: "it_cpu_utilization_pct", label: "Server CPU", unit: "%", decimals: 1 },
  { key: "it_network_ingress_mbps", label: "Network Ingress", unit: "Mbps", decimals: 0 },
];

export default function SensorGrid({ sensors }) {
  // We use a ref to store historical data across renders without causing re-renders itself
  const historyRef = useRef({});

  // Initialize history
  if (Object.keys(historyRef.current).length === 0) {
    DISPLAY_SENSORS.forEach(s => {
      historyRef.current[s.key] = Array(30).fill(null);
    });
  }

  // Update history when new sensors arrive
  useEffect(() => {
    if (!sensors || Object.keys(sensors).length === 0) return;
    DISPLAY_SENSORS.forEach(s => {
      if (sensors[s.key] !== undefined) {
        historyRef.current[s.key].shift();
        historyRef.current[s.key].push(sensors[s.key]);
      }
    });
  }, [sensors]);

  const chartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    animation: { duration: 0 }, // Disable animation for real-time streaming
    plugins: {
      legend: { display: false },
      tooltip: { enabled: false }
    },
    scales: {
      x: { display: false },
      y: { display: false, beginAtZero: false }
    },
    elements: {
      point: { radius: 0 },
      line: { tension: 0.25, borderWidth: 2, borderColor: '#0a84ff' }
    }
  };

  return (
    <section className="panel panel-sensors" id="sensorPanel">
      <div className="panel-header">
        <h2>◇ SENSORS</h2>
      </div>
      <div className="panel-body">
        <div id="sensorGrid" className="sensor-grid-container">
          {DISPLAY_SENSORS.map(s => {
            const val = sensors[s.key];
            const dataArr = historyRef.current[s.key];
            const data = {
              labels: Array(30).fill(''),
              datasets: [{ data: [...dataArr] }]
            };

            return (
              <div key={s.key} className="sensor-card">
                <div className="sensor-label" title={s.label}>{s.label}</div>
                <div className="sensor-value">
                  {val !== undefined ? val.toFixed(s.decimals) : "—"}
                  <span className="sensor-unit"> {s.unit}</span>
                </div>
                <div style={{ height: '40px', marginTop: '8px', width: '100%' }}>
                  <Line data={data} options={chartOptions} />
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
