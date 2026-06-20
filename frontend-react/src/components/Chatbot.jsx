import React, { useState, useEffect, useRef } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import './Chatbot.css';

const markdownComponents = {
  table: ({ children }) => (
    <div className="table-wrapper">
      <table>{children}</table>
    </div>
  ),
};

export default function Chatbot({ messages, isThinking, onSendMessage, onClearChat, onToggleCollapse, onFeedback }) {
  const [input, setInput] = useState("");
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isThinking]);

  const handleSend = () => {
    if (input.trim() === "") return;
    onSendMessage(input);
    setInput("");
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter') {
      handleSend();
    }
  };

  const exportChat = () => {
    if (messages.length <= 1) return; // Only initial bot message
    const formatted = messages.map(msg => {
      const time = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
      const role = msg.sender === 'user' ? 'Operator' : 'OWL';
      let content = `### [${time}] ${role}\n\n${msg.text}\n\n`;
      if (msg.sources && msg.sources.length > 0) {
        content += `*Sources: ${msg.sources.join(', ')}*\n\n`;
      }
      content += `---\n\n`;
      return content;
    }).join("");

    const blob = new Blob([formatted], { type: "text/markdown" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `OWL_Chat_Export_${new Date().toISOString().split('T')[0]}.md`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  return (
    <section className="panel panel-chat" id="chatPanel">
      <div className="panel-header">
        <h2>💬 OWL VIRTUAL ASSISTANT</h2>
        <div className="chatbot-header-actions">
          <button className="btn-chat-action btn-clear-chat" onClick={onClearChat} title="Clear Chat History">
            🗑️
          </button>
          <button className="btn-chat-action btn-export-chat" onClick={exportChat} title="Export Chat History">
            📤
          </button>
          {onToggleCollapse && (
            <button className="btn-collapse-sidebar" onClick={onToggleCollapse} title="Collapse Sidebar">
              ✕
            </button>
          )}
        </div>
      </div>
      <div className="panel-body chatbot-body">
        <div className="chat-messages">
          {messages.map((msg, index) => (
            <div key={msg.id || index} className={`chat-message ${msg.sender}`}>
              <div className={`chat-bubble ${msg.sender === 'bot' && !msg.completed ? 'streaming' : ''}`}>
                {msg.sender === 'bot' ? (
                  <>
                    <div className="prompt-header bot-header">🤖 OWL-AI SYSTEM</div>
                    <ReactMarkdown remarkPlugins={[remarkGfm]} components={markdownComponents}>{msg.text}</ReactMarkdown>
                    {msg.sources && msg.sources.length > 0 && msg.completed && (
                      <div className="chat-sources">
                        <span className="sources-label">Sources:</span>
                        {msg.sources.map(src => (
                          <span key={src} className="source-tag">{src}</span>
                        ))}
                      </div>
                    )}
                    {index > 0 && onFeedback && msg.completed && (
                      <div className="chat-feedback">
                        <button 
                          className={`btn-feedback thumbs-up ${msg.feedback === 1 ? 'active' : ''}`}
                          onClick={() => onFeedback(msg.id, 1)}
                          disabled={msg.feedback !== undefined}
                          title="Helpful Response"
                        >
                          👍
                        </button>
                        <button 
                          className={`btn-feedback thumbs-down ${msg.feedback === -1 ? 'active' : ''}`}
                          onClick={() => onFeedback(msg.id, -1)}
                          disabled={msg.feedback !== undefined}
                          title="Unhelpful Response"
                        >
                          👎
                        </button>
                      </div>
                    )}
                  </>
                ) : (
                  <>
                    <div className="prompt-header user-header">👤 OPERATOR</div>
                    <div className="user-msg-text">{msg.text}</div>
                  </>
                )}
              </div>
            </div>
          ))}
          {isThinking && (
            <div className="chat-message bot thinking">
              <div className="chat-bubble">
                <div className="prompt-header bot-header">🤖 OWL-AI SYSTEM</div>
                <div className="thinking-dots">
                  <span></span>
                  <span></span>
                  <span></span>
                </div>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>
        <div className="chat-input-area">
          <span className="chat-input-prompt">SYS@OP&gt;</span>
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask about the datacenter..."
            autoComplete="off"
          />
          <button onClick={handleSend} className="btn-send">▶</button>
        </div>
      </div>
    </section>
  );
}
