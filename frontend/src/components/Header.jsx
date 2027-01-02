/**
 * Header – Premium aerospace application header.
 * Shows: logo, title, mode selector, backend status, PINN status, clock.
 */
import React, { useState, useEffect } from 'react'

function TurbineIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
      <circle cx="12" cy="12" r="2" fill="currentColor" stroke="none" />
      <path d="M12 10 C12 6 16 2 20 4 C16 6 14 10 12 12" stroke="#4da3ff" />
      <path d="M12 10 C8 8 4 4 4 8 C6 12 10 12 12 12" stroke="#00d4ff" />
      <path d="M12 14 C16 16 18 20 14 22 C12 18 12 14 12 12" stroke="#56cfb2" />
      <circle cx="12" cy="12" r="3" fill="none" stroke="rgba(77,163,255,0.4)" />
    </svg>
  )
}

export default function Header({ mode, onModeChange, backendStatus, modelStatus }) {
  const [now, setNow] = useState(new Date())

  useEffect(() => {
    const id = setInterval(() => setNow(new Date()), 1000)
    return () => clearInterval(id)
  }, [])

  const fmtDate = now.toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' })
  const fmtTime = now.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', second: '2-digit' })

  const connClass = backendStatus === 'connected' ? 'connected'
                  : backendStatus === 'checking'   ? 'checking'
                  : 'disconnected'
  const connLabel = backendStatus === 'connected' ? 'Backend Online'
                  : backendStatus === 'checking'   ? 'Checking…'
                  : 'Offline'

  return (
    <header className="app-header">
      {/* Left: logo + title */}
      <div className="header-left">
        <div className="header-logo">
          <TurbineIcon />
        </div>
        <div className="header-title-group">
          <h1 className="header-title">AeroTwin</h1>
          <div className="header-subtitle">Turbine Blade Digital Twin · Advanced Thermal Analysis</div>
        </div>
      </div>

      {/* Centre: mode selector */}
      <div className="header-center">
        <div className="mode-toggle">
          <button
            className={`mode-btn ${mode === 'demo' ? 'active' : ''}`}
            onClick={() => onModeChange('demo')}
            title="Demo mode – heatmap patterns, no backend required"
          >
            Demo
          </button>
          <button
            className={`mode-btn ${mode === 'live' ? 'active' : ''}`}
            onClick={() => onModeChange('live')}
            title="Live mode – real PINN predictions from backend"
          >
            Live
          </button>
        </div>
      </div>

      {/* Right: statuses + clock */}
      <div className="header-right">
        {/* Backend */}
        <div className={`status-pill ${connClass}`} title={`Backend: ${connLabel}`}>
          <span className={`status-dot ${backendStatus === 'checking' ? 'pulse' : ''}`} />
          <span>{connLabel}</span>
        </div>

        {/* PINN model */}
        {modelStatus && (
          <div className="status-pill connected" title="PINN model loaded">
            <span className="status-dot" />
            <span>PINN Ready</span>
          </div>
        )}

        {/* Clock */}
        <div className="header-datetime">{fmtDate} · {fmtTime}</div>
      </div>
    </header>
  )
}
