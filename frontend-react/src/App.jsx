import React, { useState, useMemo, useEffect, useCallback } from 'react';
import './App.css';
import { useWebSocket } from './hooks/useWebSocket';
import { useNotifications } from './hooks/useNotifications';

import DatacenterMap from './components/DatacenterMap';
import AlertPanel from './components/AlertPanel';
import SensorGrid from './components/SensorGrid';
import AnalyticsPanel from './components/AnalyticsPanel';
import Chatbot from './components/Chatbot';
import AnomalyInjector from './components/AnomalyInjector';
function App() {
  const {
    isMuted,
    notify,
    toggleMute,
    requestPermission
  } = useNotifications();

  useEffect(() => {
    requestPermission();
  }, [requestPermission]);

  const handleAlert = (alertData) => {
    const severityLabel = alertData.severity === 1 ? 'Warning' : alertData.severity === 2 ? 'Critical' : 'Emergency';
    notify(
      `🚨 OWL ALERT: ${alertData.anomaly_id} (${severityLabel})`,
      `${alertData.anomaly_name} in ${alertData.subsystem} subsystem`,
      alertData.severity
    );
  };


  const {
    isConnected,
    tickCount,
    timestamp,
    sensors,
    zoneStates,
    activeAlertCount,
    alerts,
    chatMessages,
    isChatThinking,
    sendChatMessage,
    clearChat,
    acknowledgeAlert,
    predictiveWarning,
    submitFeedback
  } = useWebSocket({ 
    onAlert: handleAlert
  });

  const [activeTab, setActiveTab] = useState('overview');
  const [isChatCollapsed, setIsChatCollapsed] = useState(false);
  const [theme, setTheme] = useState(() => {
    return localStorage.getItem('theme') || 'dark';
  });

  const [historyAlerts, setHistoryAlerts] = useState([]);
  const [historyLoading, setHistoryLoading] = useState(false);

  const fetchAlertHistory = useCallback(async () => {
    setHistoryLoading(true);
    try {
      const response = await fetch("http://localhost:8000/api/alerts/");
      if (response.ok) {
        const data = await response.json();
        setHistoryAlerts(data.events || []);
      }
    } catch (e) {
      console.error("Failed to fetch alert history:", e);
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchAlertHistory();
  }, [fetchAlertHistory]);

  useEffect(() => {
    if (activeTab === 'alerts') {
      fetchAlertHistory();
    }
  }, [activeTab, fetchAlertHistory, alerts]);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('theme', theme);
  }, [theme]);

  const toggleTheme = () => {
    setTheme(prev => prev === 'dark' ? 'light' : 'dark');
  };

  // Compute active map status string based on severity
  const mapStatus = useMemo(() => {
    if (activeAlertCount === 0) return "NORMAL";
    const maxSeverity = Math.max(0, ...Object.values(alerts).map(a => a.severity || 1));
    if (maxSeverity >= 3) return "EMERGENCY";
    if (maxSeverity === 2) return "CRITICAL";
    if (maxSeverity === 1) return "WARNING";
    return "NORMAL";
  }, [activeAlertCount, alerts]);


  return (
    <div className="App">
      {/* Header */}
      <header className="header">
        <div className="header-left">
          <div className="logo">
            <span className="logo-icon">◈</span>
            <h1>DC AGENT</h1>
          </div>
          <span className="header-subtitle">Cupertino Console</span>
        </div>

        {/* Navigation Tabs (iOS Segmented Control) */}
        <div className="segmented-control-container">
          <div className="segmented-control">
            <button 
              className={activeTab === 'overview' ? 'active' : ''} 
              onClick={() => setActiveTab('overview')}
            >
              Overview
            </button>
            <button 
              className={activeTab === 'sensors' ? 'active' : ''} 
              onClick={() => setActiveTab('sensors')}
            >
              Sensors
            </button>
            <button 
              className={activeTab === 'analytics' ? 'active' : ''} 
              onClick={() => setActiveTab('analytics')}
            >
              Analytics
            </button>
            <button 
              className={activeTab === 'alerts' ? 'active' : ''} 
              onClick={() => setActiveTab('alerts')}
            >
              Alerts {activeAlertCount > 0 && `(${activeAlertCount})`}
            </button>
            <button 
              className={activeTab === 'simulation' ? 'active' : ''} 
              onClick={() => setActiveTab('simulation')}
            >
              Simulation
            </button>
          </div>
        </div>

        <div className="header-right">
          <button 
            className="btn-theme-toggle"
            onClick={toggleTheme}
            title={theme === 'dark' ? "Switch to Light Mode" : "Switch to Dark Mode"}
          >
            {theme === 'dark' ? '☀️' : '🌙'}
          </button>
          <button 
            className={`btn-mute-toggle ${isMuted ? 'muted' : ''}`}
            onClick={toggleMute}
            title={isMuted ? "Unmute Alerts" : "Mute Alerts"}
          >
            {isMuted ? '🔇' : '🔔'}
          </button>
          <button 
            className={`btn-toggle-chat ${isChatCollapsed ? 'collapsed' : ''}`}
            onClick={() => setIsChatCollapsed(!isChatCollapsed)}
            title={isChatCollapsed ? "Show Chatbot" : "Hide Chatbot"}
          >
            💬 Chat
          </button>
          <div className="status-indicator">
            <span className={`status-dot ${isConnected ? 'connected' : 'disconnected'}`}></span>
            <span className="status-text">{isConnected ? 'Connected' : 'Connecting...'}</span>
          </div>
          <div className="header-stats">
            <div className="stat">
              <span className="stat-label">Ticks</span>
              <span className="stat-value">{tickCount}</span>
            </div>
          </div>
        </div>
      </header>

      {predictiveWarning && (
        <div className="predictive-warning-banner">
          <span className="warning-icon">⚠️</span>
          <span className="warning-text">
            <strong>PREDICTIVE WARNING:</strong> Anomaly drift detected. <strong>{predictiveWarning.anomaly_name}</strong> may occur in approximately 5 minutes.
          </span>
          <span className="warning-timestamp">{new Date(predictiveWarning.timestamp).toLocaleTimeString()}</span>
        </div>
      )}

      {/* Split Layout Container */}
      <div className={`app-workspace ${isChatCollapsed ? 'chat-collapsed' : ''}`}>
        <main className="dashboard-main">
          {activeTab === 'overview' && (
            <div className="tab-pane active-pane">
              <div className="overview-layout">
                <DatacenterMap zoneStates={zoneStates} status={mapStatus} />
                <AlertPanel alerts={alerts} activeCount={activeAlertCount} isCompact={true} onAcknowledge={acknowledgeAlert} />
              </div>
            </div>
          )}
          {activeTab === 'sensors' && (
            <div className="tab-pane active-pane">
              <SensorGrid sensors={sensors} />
            </div>
          )}
          {activeTab === 'analytics' && (
            <div className="tab-pane active-pane">
              <AnalyticsPanel currentTimestamp={timestamp} />
            </div>
          )}
          {activeTab === 'alerts' && (
            <div className="tab-pane active-pane">
              <AlertPanel 
                alerts={alerts} 
                activeCount={activeAlertCount} 
                isCompact={false} 
                onAcknowledge={acknowledgeAlert} 
                historyAlerts={historyAlerts}
                historyLoading={historyLoading}
                onRefreshHistory={fetchAlertHistory}
              />
            </div>
          )}
          {activeTab === 'simulation' && (
            <div className="tab-pane active-pane">
              <AnomalyInjector />
            </div>
          )}
        </main>
        
        <aside className="dashboard-sidebar">
          <Chatbot 
            messages={chatMessages} 
            isThinking={isChatThinking} 
            onSendMessage={sendChatMessage} 
            onClearChat={clearChat}
            onToggleCollapse={() => setIsChatCollapsed(true)}
            onFeedback={submitFeedback}
          />
        </aside>
      </div>
    </div>
  );
}

export default App;
