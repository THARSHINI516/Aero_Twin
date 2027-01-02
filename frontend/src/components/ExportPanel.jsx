/**
 * ExportPanel – Export prediction history as CSV or text report.
 */
import React, { useState } from 'react'

export default function ExportPanel({ history, mode, lastPrediction }) {
  const [msg, setMsg] = useState(null)

  const flash = (text, ok=true) => {
    setMsg({ text, ok })
    setTimeout(() => setMsg(null), 3000)
  }

  const exportCSV = () => {
    if (!history.length) { flash('No predictions to export.', false); return }
    const header = 'Timestamp,X,Y,Z,Time,Temperature_K,Unit,Model\n'
    const rows = history.map(h =>
      `"${h.timestamp}",${h.x},${h.y},${h.z},${h.t},${h.predicted_temperature},"K","${h.model}"`
    ).join('\n')
    const blob = new Blob([header+rows], { type:'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href=url; a.download=`aerotwin-predictions-${Date.now()}.csv`; a.click()
    URL.revokeObjectURL(url)
    flash(`Exported ${history.length} predictions as CSV.`)
  }

  const exportReport = () => {
    const now = new Date().toLocaleString()
    const pred = lastPrediction
    const lines = [
      '====================================================',
      '  AeroTwin – Turbine Blade Digital Twin',
      '  Prediction Report',
      '====================================================',
      `  Generated: ${now}`,
      `  Mode: ${mode}`,
      '',
      '-- Last Prediction --',
      pred
        ? [
            `  Temperature : ${pred.predicted_temperature.toFixed(4)} K`,
            `  X           : ${pred.x ?? '—'}`,
            `  Y           : ${pred.y ?? '—'}`,
            `  Z           : ${pred.z ?? '—'}`,
            `  Time        : ${pred.t ?? '—'}`,
            `  Model       : ${pred.model || 'PINN'}`,
            `  Timestamp   : ${pred.timestamp || '—'}`,
          ].join('\n')
        : '  No prediction available.',
      '',
      '-- Prediction History --',
      history.length
        ? history.map((h,i) =>
            `  #${i+1}  ${h.timestamp?.slice(11,19)||''}  T=${h.predicted_temperature.toFixed(2)}K  x=${h.x.toFixed(2)} y=${h.y.toFixed(2)} z=${h.z.toFixed(2)} t=${h.t.toFixed(2)}`
          ).join('\n')
        : '  No history.',
      '',
      '-- Model Information --',
      '  Architecture  : TemperatureNet (4→64→64→64→1, tanh)',
      '  Parameters    : 8,705',
      '  Training data : SYNTHETIC analytical 3D heat-equation',
      '  Domain        : Unit cube [0,1]³ × [0,1]',
      '  Output range  : 277–380 K (synthetic)',
      '  PDE residual  : mean|f|=0.097 (PINN), 4.42 (baseline)',
      '  Validation    : NOT validated against real turbine data',
      '',
      '====================================================',
    ].join('\n')

    const blob = new Blob([lines], { type:'text/plain' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href=url; a.download=`aerotwin-report-${Date.now()}.txt`; a.click()
    URL.revokeObjectURL(url)
    flash('Report exported.')
  }

  return (
    <div className="card">
      <div className="card-header">
        <h2 className="card-title">
          <svg className="card-title-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
            <polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>
          </svg>
          Export
        </h2>
      </div>

      <div style={{padding:'10px 14px', display:'flex', flexDirection:'column', gap:8}}>
        <button className="btn btn-secondary btn-full" onClick={exportCSV}>
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
            <polyline points="14 2 14 8 20 8"/>
          </svg>
          Export CSV ({history.length} predictions)
        </button>
        <button className="btn btn-secondary btn-full" onClick={exportReport}>
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
            <polyline points="14 2 14 8 20 8"/>
            <line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/>
            <polyline points="10 9 9 9 8 9"/>
          </svg>
          Export Report (TXT)
        </button>

        {msg && (
          <div style={{
            fontSize:'0.75rem', padding:'6px 10px', borderRadius:6,
            background: msg.ok ? 'rgba(6,214,160,0.08)' : 'rgba(255,77,77,0.08)',
            border: `1px solid ${msg.ok ? 'rgba(6,214,160,0.3)' : 'rgba(255,77,77,0.3)'}`,
            color: msg.ok ? 'var(--green)' : 'var(--red)',
          }}>
            {msg.text}
          </div>
        )}

        <div style={{fontSize:'0.68rem', color:'var(--muted-2)', marginTop:2}}>
          Only real API predictions are exported. Demo heatmap patterns are not included.
        </div>
      </div>
    </div>
  )
}
