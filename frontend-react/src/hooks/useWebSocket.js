import { useState, useEffect, useRef, useCallback } from 'react';

const WS_URL = "ws://localhost:8000/ws/live";

export function useWebSocket(options = {}) {
  const { onAlert } = options;
  const onAlertRef = useRef(onAlert);

  useEffect(() => {
    onAlertRef.current = onAlert;
  }, [onAlert]);



  const [isConnected, setIsConnected] = useState(false);
  const [tickCount, setTickCount] = useState(0);
  const [timestamp, setTimestamp] = useState("");
  const [sensors, setSensors] = useState({});
  const [zoneStates, setZoneStates] = useState({});
  const [activeAlertCount, setActiveAlertCount] = useState(0);
  const [alerts, setAlerts] = useState({});
  const [chatMessages, setChatMessages] = useState([
    { id: 1, sender: "bot", text: "Hi! I'm OWL, your AI datacenter assistant. Ask me about sensor readings, anomaly history, or system status.", completed: true }
  ]);
  const [isChatThinking, setIsChatThinking] = useState(false);
  const [predictiveWarning, setPredictiveWarning] = useState(null);

  const wsRef = useRef(null);

  useEffect(() => {
    let isUnmounted = false;
    let reconnectTimeout = null;

    const connect = () => {
      if (isUnmounted) return;
      
      const ws = new WebSocket(WS_URL);
      
      ws.onopen = () => {
        console.log("[WebSocket] Connected");
        setIsConnected(true);
      };

      ws.onclose = (event) => {
        console.log("[WebSocket] Disconnected. Code:", event.code);
        setIsConnected(false);

        if (!isUnmounted) {
          console.log("[WebSocket] Reconnecting in 3s...");
          reconnectTimeout = setTimeout(connect, 3000);
        }
      };

      ws.onerror = (error) => {
        console.error("[WebSocket] Error:", error);
      };

      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          handleMessage(data);
        } catch (e) {
          console.error("[WebSocket] Parse error:", e);
        }
      };

      wsRef.current = ws;
    };

    connect();

    return () => {
      isUnmounted = true;
      clearTimeout(reconnectTimeout);
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, []);

  const handleMessage = useCallback((data) => {
    switch (data.type) {
      case "sensor_update":
        if (data.tick !== undefined) setTickCount(data.tick);
        if (data.sensors) setSensors(data.sensors);
        if (data.zone_states) setZoneStates(data.zone_states);
        if (data.active_alert_count !== undefined) setActiveAlertCount(data.active_alert_count);
        if (data.timestamp_utc) setTimestamp(data.timestamp_utc);
        
        if (data.predictive_warning) {
          setPredictiveWarning({
            anomaly_name: data.predicted_anomaly_type,
            timestamp: data.timestamp_utc
          });
        } else {
          setPredictiveWarning(null);
        }
        break;
      case "alert":
        setAlerts(prev => {
            const copy = { ...prev };
            copy[data.anomaly_id] = data;
            return copy;
        });
        if (onAlertRef.current && (data.event_type === "onset" || data.event_type === "escalation")) {
            onAlertRef.current(data);
        }
        break;
      case "alert_resolved":
        setAlerts(prev => {
            const copy = { ...prev };
            delete copy[data.anomaly_id];
            return copy;
        });
        break;
      case "chat_response":
        setChatMessages(prev => [
            ...prev,
            { id: Date.now(), sender: "bot", text: data.response, sources: data.sources || [] }
        ]);
        break;
      default:
        console.log("[WebSocket] Unknown message type:", data.type);
    }
  }, []);

  const sendChatMessage = useCallback(async (text) => {
    // Add user message instantly
    setChatMessages(prev => [
        ...prev,
        { id: Date.now() + "-user", sender: "user", text }
    ]);
    setIsChatThinking(true);
    
    // Add a placeholder bot message that we will stream into
    const botMsgId = Date.now() + "-bot";
    setChatMessages(prev => [
        ...prev,
        { id: botMsgId, sender: "bot", text: "", sources: [], completed: false }
    ]);
    
    try {
        const response = await fetch("http://localhost:8000/api/chat/stream", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ message: text })
        });
        
        if (!response.ok) {
            if (response.status === 429) {
                setChatMessages(prev => 
                    prev.map(m => m.id === botMsgId ? { ...m, text: "⚠️ Rate limit exceeded. Please wait a moment before sending more messages.", completed: true } : m)
                );
                return;
            }
            throw new Error("Network error");
        }
        
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let botText = "";
        let botSources = [];
        
        setIsChatThinking(false); // Done thinking, now typing

        while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split("\n");
            buffer = lines.pop(); // Keep incomplete line
            
            for (const line of lines) {
                const cleanLine = line.trim();
                if (cleanLine.startsWith("data: ")) {
                    try {
                        const parsed = JSON.parse(cleanLine.substring(6));
                        if (parsed.token) {
                            botText += parsed.token;
                        }
                        if (parsed.sources && parsed.sources.length > 0) {
                            botSources = parsed.sources;
                        }
                        // Update the specific bot message
                        setChatMessages(prev => 
                            prev.map(m => m.id === botMsgId ? { ...m, text: botText, sources: botSources } : m)
                        );
                    } catch (e) {
                        console.error("Parse line error:", e, cleanLine);
                    }
                }
            }
        }
        
        // Streaming completed successfully
        setChatMessages(prev => 
            prev.map(m => m.id === botMsgId ? { ...m, completed: true } : m)
        );
    } catch (e) {
        console.error("Chat error:", e);
        setChatMessages(prev => 
            prev.map(m => m.id === botMsgId ? { ...m, text: "⚠️ Error connecting to chatbot service.", completed: true } : m)
        );
    } finally {
        setIsChatThinking(false);
    }
  }, []);

  const acknowledgeAlert = useCallback(async (eventId, notes, anomalyId = null) => {
    if (!eventId) return false;
    
    try {
      const response = await fetch(`http://localhost:8000/api/alerts/${eventId}/ack`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({ notes })
      });
      
      if (!response.ok) throw new Error("Failed to acknowledge");
      
      // Update local state to reflect acknowledgment
      setAlerts(prev => {
        const copy = { ...prev };
        let targetAnomalyId = anomalyId;
        if (!targetAnomalyId) {
          const found = Object.values(copy).find(a => a.id === eventId);
          if (found) {
            targetAnomalyId = found.anomaly_id;
          }
        }
        if (targetAnomalyId && copy[targetAnomalyId]) {
          copy[targetAnomalyId] = {
            ...copy[targetAnomalyId],
            acknowledged: 1,
            ack_notes: notes,
            ack_timestamp: new Date().toISOString()
          };
        }
        return copy;
      });
      return true;
    } catch (e) {
      console.error("Ack error:", e);
      return false;
    }
  }, []);

  const clearChat = useCallback(async () => {
    try {
      await fetch("http://localhost:8000/api/chat/clear", {
        method: "POST"
      });
    } catch (e) {
      console.error("Failed to clear backend chat history:", e);
    }
    setChatMessages([
      { id: 1, sender: "bot", text: "Hi! I'm OWL, your AI datacenter assistant. Ask me about sensor readings, anomaly history, or system status." }
    ]);
  }, []);

  const submitFeedback = useCallback(async (botMsgId, rating) => {
    const idx = chatMessages.findIndex(m => m.id === botMsgId);
    if (idx <= 0) return false;
    
    const botMsg = chatMessages[idx];
    const userMsg = chatMessages[idx - 1];
    
    if (!userMsg || userMsg.sender !== "user") return false;
    
    try {
      const response = await fetch("http://localhost:8000/api/feedback/", {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          message: userMsg.text,
          response: botMsg.text,
          sources: botMsg.sources || [],
          rating: rating
        })
      });
      
      if (response.ok) {
        setChatMessages(prev => 
          prev.map(m => m.id === botMsgId ? { ...m, feedback: rating } : m)
        );
        return true;
      }
    } catch (e) {
      console.error("Feedback submission error:", e);
    }
    return false;
  }, [chatMessages]);

  return {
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
  };
}
