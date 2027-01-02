/**
 * BackendMonitor – Live backend health monitoring panel.
 * Polls /health endpoint every 10 s. Shows real connection status.
 */
import React, { useState, useEffect, useRef } from 'react'

const POLL_MS = 10000

export default function BackendMonitor({ onStatusChange }) {
  const [status, setStatus]       = useState('checking') // checking | connected | disconnected
  const [modelLoaded, setModelLoaded] = useState(false)
  const [lastOk, setLastOk]       = useState(null)
  const [lastErr, setLastErr]     = useState(null)
  const [latency, setLatency]     = useState(null)
  const timerRef                  = useRef(null)

  const check = async () => {
    const t0 = Date.now()
    try {
      const r = await fetch('http://localhost:8000/health', { signal: AbortSignal.timeout(4000) })
      const ms = Date.now() - t0
      if (r.ok) {
        const data = await r.json()
        setStatus('connected')
        setModelLoaded(data.model_loaded)
        setLastOk(new Date().toLocaleTimeString())
        setLatency(ms)
        setLastErr(null)
        onStatusChange && onStatusChange('connected', data.model_loaded)
      } else {
        throw new Error(`HTTP ${r.status}`)
      }
    } catch(e) {
      setStatus('disconnected')
      setLastErr(e.message || 'Connection failed')
      setLatency(null)
      onStatusChange && onStatusChange('disconnected', false)
    }
  }

  useEffect(() => {
    check()
    timerRef.current = setInterval(check, POLL_MS)
    return () => clearInterval(timerRef.current)
  }, [])

  const statusColor = status==='connected' ? 'var(--green)' : status==='checking' ? 'var(--yellow)' : 'var(--red)'
  const statusIcon  = status==='connected' ? '●' : status==='checking' ? '◌' : '○'

  return (
    <div className="card">
      <div className="card-header">
        <h2 className="card-title">
          <svg className="card-title-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <rect x="2" y="3" width="20" height="14" rx="2"/><line x1="8" y1="21" x2="16" y2="21"/><line x1="12" y1="17" x2="12" y2="21"/>
          </svg>
          Backend Monitor
        </h2>
        <button className="btn btn-ghost" onClick={check} title="Check now" style={{fontSize:'0.72rem'}}>
          Refresh
        </button>
      </div>

      <div className="info-row">
        <span className="info-row-label">Connection</span>
        <span className="info-row-value" style={{color: statusColor}}>
          {statusIcon} {status.charAt(0).toUpperCase()+status.slice(1)}
        </span>
      </div>
      <div className="info-row">
        <span className="info-row-label">API</span>
        <span className="info-row-value accent">http://localhost:8000</span>
      </div>
      <div className="info-row">
        <span className="info-row-label">PINN Model</span>
        <span className={`info-row-value ${modelLoaded ? 'green' : 'muted'}`}>
          {modelLoaded ? 'Loaded' : 'Not loaded'}
        </span>
      </div>
      <div className="info-row">
        <span className="info-row-label">Latency</span>
        <span className="info-row-value accent">
          {latency !== null ? `${latency} ms` : '—'}
        </span>
      </div>
      <div className="info-row">
        <span className="info-row-label">Last OK</span>
        <span className="info-row-value muted">{lastOk || '—'}</span>
      </div>
      {lastErr && (
        <div className="info-row">
          <span className="info-row-label">Last Error</span>
          <span className="info-row-value red" style={{fontSize:'0.7rem', wordBreak:'break-all'}}>{lastErr}</span>
        </div>
      )}
      <div className="info-row">
        <span className="info-row-label">Poll interval</span>
        <span className="info-row-value muted">{POLL_MS/1000} s</span>
      </div>
    </div>
  )
}
