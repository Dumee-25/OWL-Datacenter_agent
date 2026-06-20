import React from 'react';
import './DatacenterMap.css';

const ZONES = [
  { id: 'pwr_a', label: 'PDU A', col: 1, row: 1, w: 2, h: 2, sub: 'POWER' },
  { id: 'pwr_b', label: 'PDU B', col: 1, row: 3, w: 2, h: 2, sub: 'POWER' },
  { id: 'pwr_c', label: 'PDU C', col: 1, row: 5, w: 2, h: 2, sub: 'POWER' },
  { id: 'ups', label: 'UPS System', col: 1, row: 7, w: 2, h: 2, sub: 'POWER' },
  
  { id: 'it_rack_1', label: 'Rack 1', col: 4, row: 2, w: 2, h: 2, sub: 'IT' },
  { id: 'it_rack_2', label: 'Rack 2', col: 4, row: 4, w: 2, h: 2, sub: 'IT' },
  { id: 'it_rack_3', label: 'Rack 3', col: 4, row: 6, w: 2, h: 2, sub: 'IT' },
  { id: 'it_rack_4', label: 'Rack 4', col: 7, row: 2, w: 2, h: 2, sub: 'IT' },
  { id: 'it_rack_5', label: 'Rack 5', col: 7, row: 4, w: 2, h: 2, sub: 'IT' },
  { id: 'it_rack_6', label: 'Rack 6', col: 7, row: 6, w: 2, h: 2, sub: 'IT' },

  { id: 'crac_1', label: 'CRAC 1', col: 10, row: 1, w: 3, h: 2, sub: 'THERMAL' },
  { id: 'crac_2', label: 'CRAC 2', col: 10, row: 3, w: 3, h: 2, sub: 'THERMAL' },
  { id: 'chiller', label: 'Chiller', col: 10, row: 7, w: 3, h: 2, sub: 'THERMAL' },

  { id: 'door_mez', label: '🚪 MEZ Door', col: 6, row: 8, w: 2, h: 1, sub: 'SECURITY' },
  { id: 'sensor_env', label: 'ENV Ambient', col: 6, row: 1, w: 2, h: 1, sub: 'ENVIRONMENTAL' },
  
  { id: 'comp_1', label: 'System Core', col: 10, row: 5, w: 3, h: 2, sub: 'COMPOSITE' }
];

export default function DatacenterMap({ zoneStates, status }) {
  const getZoneClass = (subsystem) => {
    const severity = zoneStates[subsystem] || 0;
    if (severity >= 3) return "zone-emergency";
    if (severity === 2) return "zone-critical";
    if (severity === 1) return "zone-warning";
    return "zone-normal";
  };

  const getBadgeClass = () => {
    if (status === "EMERGENCY") return "emergency";
    if (status === "CRITICAL") return "critical";
    if (status === "WARNING") return "warning";
    return "";
  };

  return (
    <section className="panel panel-map" id="mapPanel" style={{ borderColor: status !== "NORMAL" ? "var(--red)" : "" }}>
      <div className="panel-header">
        <h2>◆ DATACENTER MAP</h2>
        <span className={`panel-badge ${getBadgeClass()}`}>{status}</span>
      </div>
      <div className="panel-body">
        <div className="dc-map-container">
          <div className="dc-grid">
            {ZONES.map(z => (
              <div 
                key={z.id}
                className={`zone ${getZoneClass(z.sub)}`}
                style={{
                  gridColumn: `${z.col} / span ${z.w}`,
                  gridRow: `${z.row} / span ${z.h}`
                }}
              >
                {z.label}
              </div>
            ))}
            {/* Aisle Labels */}
            <div className="aisle aisle-hot" style={{ gridColumn: "3 / span 1", gridRow: "2 / span 6" }}>HOT AISLE</div>
            <div className="aisle aisle-cold" style={{ gridColumn: "6 / span 1", gridRow: "2 / span 6" }}>COLD AISLE</div>
            <div className="aisle aisle-hot" style={{ gridColumn: "9 / span 1", gridRow: "2 / span 6" }}>HOT AISLE</div>
          </div>
        </div>
      </div>
    </section>
  );
}
