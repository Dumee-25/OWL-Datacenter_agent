import React, { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import './AlertPanel.css';

export default function AlertPanel({ 
  alerts, 
  activeCount, 
  isCompact, 
  onAcknowledge,
  historyAlerts = [],
  historyLoading = false,
  onRefreshHistory
}) {
  const alertList = Object.values(alerts).sort((a, b) => b.severity - a.severity);
  const displayList = isCompact ? alertList.slice(0, 4) : alertList;
  
  const [ackNotes, setAckNotes] = useState("");
  const [activeAckId, setActiveAckId] = useState(null);

  const handleAckSubmit = async (alertId, anomalyId = null) => {
    if (onAcknowledge) {
      const success = await onAcknowledge(alertId, ackNotes, anomalyId);
      if (success) {
        setActiveAckId(null);
        setAckNotes("");
        if (onRefreshHistory) {
          onRefreshHistory();
        }
      }
    }
  };

  const formatTimestamp = (tsStr) => {
    if (!tsStr) return "";
    try {
      // Clean up ISO format for retro display
      const cleaned = tsStr.replace("Z", "").replace("T", " ");
      if (cleaned.includes(".")) {
        return cleaned.split(".")[0] + " UTC";
      }
      return cleaned + " UTC";
    } catch (e) {
      return tsStr;
    }
  };

  // Render Compact view (Overview tab)
  if (isCompact) {
    return (
      <section className="panel panel-alerts compact-view" id="alertPanelCompact">
        <div className="panel-header">
          <h2>⚡ ACTIVE ALERTS</h2>
          <span className="panel-badge badge-count" id="activeAlertCount">
            {activeCount} Active
          </span>
        </div>
        <div className="panel-body" id="alertList">
          {displayList.length === 0 ? (
            <div className="empty-state">No active alerts — all systems nominal</div>
          ) : (
            displayList.map(alert => (
              <div key={alert.anomaly_id} className={`alert-item severity-${alert.severity} compact`}>
                <div className="alert-header">
                  <span className="alert-id">{alert.anomaly_id}</span>
                  <span className={`alert-severity sev-${alert.severity}`}>
                    {alert.severity === 1 ? '⚠️ WARNING' : alert.severity === 2 ? '🔶 CRITICAL' : '🔴 EMERGENCY'}
                  </span>
                </div>
                <div className="alert-name">{alert.anomaly_name}</div>
                <div className="alert-details">
                  {alert.subsystem} • {(alert.confidence * 100).toFixed(0)}% Confidence
                </div>
              </div>
            ))
          )}
        </div>
      </section>
    );
  }

  // Render Full View (Alerts tab)
  return (
    <section className="panel panel-alerts full-view" id="alertPanelFull">
      <div className="panel-header">
        <h2>⚡ INCIDENT OPERATIONS & MANAGEMENT CENTER</h2>
        <span className="panel-badge badge-count">
          {activeCount} Active Anomalies
        </span>
      </div>

      <div className="panel-body alerts-page-body">
        {/* Active Alerts Sub-Section */}
        <div className="alerts-section active-alerts-section">
          <h3>⚡ ACTIVE ALERTS</h3>
          <div className="active-alerts-list">
            {alertList.length === 0 ? (
              <div className="empty-state">No active alerts — all systems nominal</div>
            ) : (
              alertList.map(alert => (
                <div key={alert.anomaly_id} className={`alert-item severity-${alert.severity}`}>
                  <div className="alert-header">
                    <span className="alert-id">{alert.anomaly_id}</span>
                    <span className={`alert-severity sev-${alert.severity}`}>
                      {alert.severity === 1 ? '⚠️ WARNING' : alert.severity === 2 ? '🔶 CRITICAL' : '🔴 EMERGENCY'}
                    </span>
                  </div>
                  <div className="alert-name">{alert.anomaly_name}</div>
                  <div className="alert-details">
                    {alert.subsystem} • {(alert.confidence * 100).toFixed(0)}% Confidence
                  </div>
                  
                  {alert.acknowledged === 1 && (
                    <div className="alert-ack-status">
                      <span className="ack-badge">✓ Acknowledged</span>
                      {alert.ack_notes && (
                        <span className="ack-notes-display">"{alert.ack_notes}"</span>
                      )}
                    </div>
                  )}

                  {alert.explanation && (
                    <div className="alert-explanation">
                      <ReactMarkdown>{alert.explanation}</ReactMarkdown>
                    </div>
                  )}

                  {alert.contributing_sensors && alert.contributing_sensors.length > 0 && (
                    <div className="alert-sensors">
                      {alert.contributing_sensors.map(sensor => (
                        <span key={sensor} className="sensor-tag">{sensor}</span>
                      ))}
                    </div>
                  )}

                  {alert.id && (
                    <div className="alert-actions">
                      <button 
                        className="btn-download-report" 
                        onClick={() => window.open(`http://localhost:8000/api/alerts/${alert.id}/report`, '_blank')}
                        title="Download Incident Report PDF"
                      >
                        ⬇ Download PDF
                      </button>

                      {alert.acknowledged === 0 && activeAckId !== alert.id && (
                        <button 
                          className="btn-ack" 
                          onClick={() => setActiveAckId(alert.id)}
                          title="Acknowledge Alert"
                        >
                          ✓ Acknowledge
                        </button>
                      )}
                    </div>
                  )}

                  {activeAckId === alert.id && (
                    <div className="ack-form">
                      <textarea 
                        className="ack-notes-input"
                        value={ackNotes}
                        onChange={(e) => setAckNotes(e.target.value)}
                        placeholder="Enter acknowledgment notes..."
                        rows={2}
                      />
                      <div className="ack-form-actions">
                        <button className="btn-confirm-ack" onClick={() => handleAckSubmit(alert.id, alert.anomaly_id)}>
                          Confirm
                        </button>
                        <button className="btn-cancel-ack" onClick={() => { setActiveAckId(null); setAckNotes(""); }}>
                          Cancel
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              ))
            )}
          </div>
        </div>

        {/* Historical Logs Sub-Section */}
        <div className="alerts-section history-section">
          <div className="history-header">
            <h3>📂 HISTORICAL INCIDENT CHRONOLOGY</h3>
            <button className="btn-refresh-history" onClick={onRefreshHistory} title="Reload History Logs">
              ↻ Refresh
            </button>
          </div>

          <div className="history-table-container">
            {historyLoading ? (
              <div className="chart-loading">Querying sqlite database...</div>
            ) : historyAlerts.length === 0 ? (
              <div className="empty-state">No historical incidents recorded in database</div>
            ) : (
              <table className="retro-table">
                <thead>
                  <tr>
                    <th>Timestamp</th>
                    <th>Anomaly</th>
                    <th>Subsystem</th>
                    <th>Severity</th>
                    <th>Duration</th>
                    <th>Acknowledge Status</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {historyAlerts.map(event => {
                    const isResolved = event.event_type === 'resolved';
                    const durationStr = event.duration_seconds 
                      ? `${event.duration_seconds.toFixed(0)}s` 
                      : (isResolved ? 'Resolved' : 'Active');
                    
                    return (
                      <tr key={event.id} className={`history-row severity-${event.severity} ${!isResolved ? 'active-event' : ''}`}>
                        <td className="font-mono date-col">{formatTimestamp(event.timestamp_utc)}</td>
                        <td>
                          <div className="history-anomaly-name">{event.anomaly_name}</div>
                          <div className="history-anomaly-id font-mono">{event.anomaly_id}</div>
                        </td>
                        <td className="font-mono text-center">{event.subsystem}</td>
                        <td className="text-center">
                          <span className={`alert-severity sev-${event.severity}`}>
                            LVL {event.severity}
                          </span>
                        </td>
                        <td className="font-mono text-center">{durationStr}</td>
                        <td>
                          {event.acknowledged === 1 ? (
                            <div className="history-ack">
                              <span className="ack-badge">Ack'ed</span>
                              {event.ack_notes && <span className="history-ack-notes" title={event.ack_notes}>"{event.ack_notes}"</span>}
                            </div>
                          ) : (
                            <div className="history-ack">
                              {activeAckId === event.id ? (
                                <div className="ack-form inline-ack-form">
                                  <input 
                                    type="text"
                                    className="ack-notes-input inline-notes"
                                    value={ackNotes}
                                    onChange={(e) => setAckNotes(e.target.value)}
                                    placeholder="Ack notes..."
                                  />
                                  <div className="ack-form-actions inline-actions">
                                    <button className="btn-confirm-ack btn-xs" onClick={() => handleAckSubmit(event.id)}>
                                      ✓
                                    </button>
                                    <button className="btn-cancel-ack btn-xs" onClick={() => { setActiveAckId(null); setAckNotes(""); }}>
                                      ✕
                                    </button>
                                  </div>
                                </div>
                              ) : (
                                <button className="btn-ack btn-xs" onClick={() => setActiveAckId(event.id)}>
                                  Ack
                                </button>
                              )}
                            </div>
                          )}
                        </td>
                        <td>
                          <button 
                            className="btn-download-report btn-xs" 
                            onClick={() => window.open(`http://localhost:8000/api/alerts/${event.id}/report`, '_blank')}
                            title="Download PDF Incident Report"
                          >
                            PDF
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
