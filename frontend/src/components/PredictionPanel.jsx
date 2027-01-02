/**
 * PredictionPanel – Professional coordinate controls + predict button + result card.
 * Calls the real FastAPI /predict endpoint in Live mode.
 */
import React, { useState, useCallback } from 'react'

const AXIS_LABELS = {
  x: { label: 'X Position', unit: '[0–1]', color: '#ff6b6b' },
  y: { label: 'Y Position', unit: '[0–1]', color: '#4ecdc4' },
  z: { label: 'Z Position', unit: '[0–1]', color: '#45b7d1' },
  t: { label: 'Time',       unit: '[0–1]', color: '#96ceb4' },
}

function SliderField({ axis, value, onChange }) {
  const info = AXIS_LABELS[axis]
  const pct = (value * 100).toFixed(0)

  const handleNum = (e) => {
    const v = parseFloat(e.target.value)
    if (!isNaN(v)) onChange(Math.max(0, Math.min(1, v)))
  }

  return (
    <div className="control-field">
      <div className="control-label">
        <span className="control-label-text">
          <span style={{ color: info.color, fontWeight: 700, width: 14, display: 'inline-block' }}>
            {axis.toUpperCase()}
          </span>
          {info.label}
          <span style={{ fontSize: '0.68rem', color: 'var(--muted)', marginLeft: 3 }}>{info.unit}</span>
        </span>
        <input
          className="control-value-input"
          type="number"
          min="0" max="1" step="0.01"
          value={value}
          onChange={handleNum}
        />
      </div>
      <input
        type="range"
        min="0" max="1" step="0.01"
        value={value}
        style={{ '--pct': `${pct}%` }}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
    </div>
  )
}

export default function PredictionPanel({ mode, values, onChange, onPredict, prediction, loading }) {
  const [warning, setWarning] = useState(null)

  const handlePredict = useCallback(() => {
    if (loading) return
    setWarning(null)
    if (mode === 'demo') {
      setWarning('Switch to Live mode to get real PINN predictions.')
      return
    }
    onPredict()
  }, [loading, mode, onPredict])

  const getThreshold = (temp) => {
    if (!temp) return null
    if (temp > 370) return { level: 'high',   label: 'High Temperature', color: 'var(--red)' }
    if (temp > 350) return { level: 'medium', label: 'Elevated', color: 'var(--yellow)' }
    return null
  }

  const threshold = prediction ? getThreshold(prediction.predicted_temperature) : null

  return (
    <div className="card">
      <div className="card-header">
        <h2 className="card-title">
          <svg className="card-title-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/>
          </svg>
          Prediction Controls
        </h2>
        <span className={`badge ${mode === 'live' ? 'badge-green' : 'badge-yellow'}`}>
          {mode === 'live' ? 'Live' : 'Demo'}
        </span>
      </div>

      {/* Sliders */}
      {['x','y','z','t'].map(ax => (
        <SliderField key={ax} axis={ax} value={values[ax]} onChange={v => onChange({...values, [ax]:v})} />
      ))}

      {/* Predict button */}
      <div style={{ padding: '10px 14px' }}>
        <button
          className={`btn-predict ${loading ? 'loading' : ''}`}
          onClick={handlePredict}
          disabled={loading}
        >
          {loading
            ? <><span className="spinner" style={{marginRight:8}} />Computing…</>
            : '⚡ Predict Temperature'
          }
        </button>

        {warning && (
          <div style={{ marginTop: 8, fontSize: '0.75rem', color: 'var(--yellow)',
            background: 'rgba(255,209,102,0.07)', border: '1px solid rgba(255,209,102,0.2)',
            borderRadius: 6, padding: '6px 10px' }}>
            ⚠ {warning}
          </div>
        )}
      </div>

      {/* Result */}
      {prediction && (
        <div style={{ padding: '0 14px 12px' }}>
          <div className="prediction-result">
            <div className="prediction-temp-display">
              <div className="prediction-temp-value">
                {prediction.predicted_temperature.toFixed(2)}
              </div>
              <div className="prediction-temp-unit">Kelvin (K) · Synthetic domain</div>
            </div>

            <div className="prediction-meta-grid">
              <div className="prediction-meta-item">
                <div className="prediction-meta-label">X</div>
                <div className="prediction-meta-value">{prediction.x?.toFixed(3) ?? values.x.toFixed(3)}</div>
              </div>
              <div className="prediction-meta-item">
                <div className="prediction-meta-label">Y</div>
                <div className="prediction-meta-value">{prediction.y?.toFixed(3) ?? values.y.toFixed(3)}</div>
              </div>
              <div className="prediction-meta-item">
                <div className="prediction-meta-label">Z</div>
                <div className="prediction-meta-value">{prediction.z?.toFixed(3) ?? values.z.toFixed(3)}</div>
              </div>
              <div className="prediction-meta-item">
                <div className="prediction-meta-label">Time</div>
                <div className="prediction-meta-value">{prediction.t?.toFixed(3) ?? values.t.toFixed(3)}</div>
              </div>
              <div className="prediction-meta-item" style={{gridColumn:'1/-1'}}>
                <div className="prediction-meta-label">Model</div>
                <div className="prediction-meta-value" style={{color:'var(--accent-2)'}}>
                  {prediction.model || 'PINN'}
                </div>
              </div>
              <div className="prediction-meta-item" style={{gridColumn:'1/-1'}}>
                <div className="prediction-meta-label">Timestamp</div>
                <div className="prediction-meta-value" style={{fontSize:'0.7rem', color:'var(--muted)'}}>
                  {prediction.timestamp || '—'}
                </div>
              </div>
            </div>
          </div>

          {/* Threshold warning */}
          {threshold && (
            <div className="warning-banner" style={{marginTop:8, borderRadius:6, border:`1px solid rgba(255,209,102,0.2)`}}>
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
              {threshold.label} in synthetic domain
            </div>
          )}
        </div>
      )}
    </div>
  )
}
