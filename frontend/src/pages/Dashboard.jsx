/**
 * Dashboard – Main tabbed layout.
 * Tabs: Dashboard · Analysis · Model Info · Settings
 */
import React, { useState } from 'react'

import TurbineViewer       from '../components/TurbineViewer.jsx'
import PredictionPanel     from '../components/PredictionPanel.jsx'
import HeatmapSelector     from '../components/HeatmapSelector.jsx'
import PredictionHistory   from '../components/PredictionHistory.jsx'
import ComparisonPanel     from '../components/ComparisonPanel.jsx'
import TemperatureChart    from '../components/TemperatureChart.jsx'
import BackendMonitor      from '../components/BackendMonitor.jsx'
import ModelInfoPanel      from '../components/ModelInfoPanel.jsx'
import ExportPanel         from '../components/ExportPanel.jsx'

const TABS = [
  { id:'dashboard', label:'Dashboard',    icon:'⬡' },
  { id:'analysis',  label:'Analysis',     icon:'⬢' },
  { id:'model',     label:'Model Info',   icon:'◈' },
  { id:'settings',  label:'Settings',     icon:'⚙' },
]

export default function Dashboard({
  mode, values, onValuesChange, prediction, loading, onPredict,
  history, onClearHistory, onLoadCoords, backendStatus, onStatusChange,
}) {
  const [tab,          setTab]          = useState('dashboard')
  const [heatmapMode,  setHeatmapMode]  = useState('gradient')
  const [showGrid,     setShowGrid]     = useState(true)
  const [showAxes,     setShowAxes]     = useState(false)
  const [histSelected, setHistSelected] = useState(null)

  // Build prediction coords for the 3D marker (only when we have a result)
  const predCoords = prediction?.predicted_temperature
    ? { x: values.x, y: values.y, z: values.z }
    : null

  return (
    <div style={{ display:'flex', flexDirection:'column', flex:1, minHeight:0 }}>
      {/* Navigation */}
      <nav className="nav-tabs">
        {TABS.map(t => (
          <button
            key={t.id}
            className={`nav-tab ${tab===t.id ? 'active' : ''}`}
            onClick={() => setTab(t.id)}
          >
            <span style={{fontSize:'0.9rem'}}>{t.icon}</span>
            {t.label}
          </button>
        ))}
      </nav>

      {/* ── Tab: Dashboard ─────────────────────────────────── */}
      {tab === 'dashboard' && (
        <div className="page-content">
          <div className="dashboard-grid">
            {/* Left: 3D viewer */}
            <div className="viewer-area">
              <TurbineViewer
                heatmapMode={heatmapMode}
                predictionCoords={predCoords}
              />
            </div>

            {/* Right: controls */}
            <div className="side-panel">
              <PredictionPanel
                mode={mode}
                values={values}
                onChange={onValuesChange}
                onPredict={onPredict}
                prediction={prediction}
                loading={loading}
              />
              <HeatmapSelector selected={heatmapMode} onChange={setHeatmapMode} />
              <BackendMonitor onStatusChange={onStatusChange} />
            </div>
          </div>
        </div>
      )}

      {/* ── Tab: Analysis ──────────────────────────────────── */}
      {tab === 'analysis' && (
        <div className="page-content">
          <div className="analysis-grid">
            <PredictionHistory
              history={history}
              onSelect={setHistSelected}
              onClear={onClearHistory}
              onLoadCoords={(coords) => { onLoadCoords(coords); setTab('dashboard') }}
            />
            <ComparisonPanel mode={mode} />
            <TemperatureChart history={history} />
            <ExportPanel history={history} mode={mode} lastPrediction={prediction} />
          </div>
        </div>
      )}

      {/* ── Tab: Model Info ────────────────────────────────── */}
      {tab === 'model' && (
        <div className="page-content">
          <div className="model-info-grid">
            <ModelInfoPanel />
            {/* Temperature range card */}
            <div style={{display:'flex', flexDirection:'column', gap:10}}>
              <div className="card">
                <div className="card-header">
                  <h2 className="card-title">
                    <svg className="card-title-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <path d="M14 14.76V3.5a2.5 2.5 0 0 0-5 0v11.26a4.5 4.5 0 1 0 5 0z"/>
                    </svg>
                    Temperature Range
                  </h2>
                </div>
                <div className="info-row"><span className="info-row-label">T minimum (model)</span><span className="info-row-value accent">277.0 K</span></div>
                <div className="info-row"><span className="info-row-label">T maximum (model)</span><span className="info-row-value accent">380.3 K</span></div>
                <div className="info-row"><span className="info-row-label">T span</span><span className="info-row-value">103.3 K</span></div>
                <div className="info-row">
                  <span className="info-row-label">Current prediction</span>
                  <span className="info-row-value" style={{color: prediction?.predicted_temperature ? 'var(--accent-2)' : 'var(--muted)'}}>
                    {prediction?.predicted_temperature ? `${prediction.predicted_temperature.toFixed(2)} K` : '—'}
                  </span>
                </div>
                <div className="info-row"><span className="info-row-label">EEE-HPT CFD range</span><span className="info-row-value yellow">1079–1706 K</span></div>
                <div style={{padding:'8px 14px'}}>
                  <div style={{height:8, background:'linear-gradient(90deg,#0033ff,#00ccff,#00cc00,#ffcc00,#ff4400)',
                    borderRadius:4, marginBottom:6}} />
                  <div style={{display:'flex',justifyContent:'space-between',fontSize:'0.65rem',color:'var(--muted)',fontFamily:'var(--font-mono)'}}>
                    <span>277 K</span><span>328 K</span><span>380 K</span>
                  </div>
                </div>
              </div>

              {/* Validation status */}
              <div className="card">
                <div className="card-header">
                  <h2 className="card-title">
                    <svg className="card-title-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>
                      <polyline points="22 4 12 14.01 9 11.01"/>
                    </svg>
                    Validation Status
                  </h2>
                </div>
                <div className="info-row"><span className="info-row-label">Synthetic accuracy (R²)</span><span className="info-row-value green">0.9961 (PINN)</span></div>
                <div className="info-row"><span className="info-row-label">Heat eq. residual</span><span className="info-row-value green">0.097 (45× better)</span></div>
                <div className="info-row"><span className="info-row-label">Real turbine validation</span><span className="info-row-value red">Not performed</span></div>
                <div className="info-row"><span className="info-row-label">CFD comparison</span><span className="info-row-value red">Incompatible domains</span></div>
                <div className="info-row"><span className="info-row-label">LS94 experimental BC</span><span className="info-row-value yellow">Available (not integrated)</span></div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ── Tab: Settings ──────────────────────────────────── */}
      {tab === 'settings' && (
        <div className="page-content">
          <div className="settings-grid">
            {/* Viewer settings */}
            <div className="card">
              <div className="card-header">
                <h2 className="card-title">
                  <svg className="card-title-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <circle cx="12" cy="12" r="3"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14M4.93 4.93a10 10 0 0 0 0 14.14"/>
                  </svg>
                  Viewer Settings
                </h2>
              </div>
              <div style={{padding:'10px 14px', display:'flex', flexDirection:'column', gap:8}}>
                {[
                  { label:'Show Grid', state:showGrid, fn:setShowGrid },
                  { label:'Show Axes', state:showAxes, fn:setShowAxes },
                ].map(item => (
                  <label key={item.label} style={{display:'flex', justifyContent:'space-between', alignItems:'center',
                    fontSize:'0.82rem', color:'var(--text-2)', cursor:'pointer'}}>
                    {item.label}
                    <div
                      onClick={() => item.fn(v=>!v)}
                      style={{
                        width:38, height:20, borderRadius:10, cursor:'pointer', transition:'0.2s',
                        background: item.state ? 'var(--accent)' : 'var(--border-2)',
                        position:'relative',
                      }}
                    >
                      <div style={{
                        position:'absolute', top:2, width:16, height:16, borderRadius:'50%',
                        background:'white', transition:'0.2s',
                        left: item.state ? 20 : 2,
                      }} />
                    </div>
                  </label>
                ))}
              </div>
            </div>

            {/* Display settings */}
            <div className="card">
              <div className="card-header">
                <h2 className="card-title">
                  <svg className="card-title-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <rect x="2" y="3" width="20" height="14" rx="2"/><line x1="8" y1="21" x2="16" y2="21"/>
                    <line x1="12" y1="17" x2="12" y2="21"/>
                  </svg>
                  Display
                </h2>
              </div>
              <div className="info-row"><span className="info-row-label">Mode</span><span className="info-row-value accent">{mode.toUpperCase()}</span></div>
              <div className="info-row"><span className="info-row-label">Heatmap</span><span className="info-row-value">{heatmapMode.replace('_',' ')}</span></div>
              <div className="info-row"><span className="info-row-label">Backend</span><span className={`info-row-value ${backendStatus==='connected'?'green':'red'}`}>{backendStatus}</span></div>
              <div className="info-row"><span className="info-row-label">History entries</span><span className="info-row-value">{history.length}</span></div>
              <div style={{padding:'10px 14px'}}>
                <button
                  className="btn btn-danger btn-full"
                  onClick={() => { if(window.confirm('Clear all prediction history?')) onClearHistory() }}
                >
                  Clear Prediction History
                </button>
              </div>
            </div>

            {/* About */}
            <div className="card" style={{gridColumn:'1/-1'}}>
              <div className="card-header">
                <h2 className="card-title">About AeroTwin</h2>
              </div>
              <div style={{padding:'12px 14px'}}>
                <div style={{display:'grid', gridTemplateColumns:'1fr 1fr', gap:'8px 24px'}}>
                  {[
                    ['Project','AeroTwin – Turbine Blade Digital Twin'],
                    ['Framework','React + Three.js + FastAPI + PyTorch'],
                    ['Model type','Physics-Informed Neural Network (PINN)'],
                    ['Backend','uvicorn · FastAPI · Python'],
                    ['STL model','GE EEE HPT · ~20,081 triangles'],
                    ['Datasets','LS94 · EEE-HPT CFD · IR · PIV · Anemometry'],
                    ['PINN R²','0.9961 (synthetic domain)'],
                    ['Note','Synthetic training data · Not real-turbine validated'],
                  ].map(([k,v]) => (
                    <div key={k} className="info-row" style={{margin:0, padding:'4px 0', borderBottom:'none'}}>
                      <span className="info-row-label" style={{fontSize:'0.72rem'}}>{k}</span>
                      <span className="info-row-value" style={{fontSize:'0.72rem'}}>{v}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
