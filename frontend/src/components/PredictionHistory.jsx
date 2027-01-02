/**
 * PredictionHistory – Persistent prediction log with CSV export.
 * Uses localStorage for persistence.
 */
import React, { useState } from 'react'

export default function PredictionHistory({ history, onSelect, onClear, onLoadCoords }) {
  const [confirmClear, setConfirmClear] = useState(false)
  const [selected, setSelected] = useState(null)

  const handleSelect = (item) => {
    setSelected(item.timestamp)
    onSelect && onSelect(item)
  }

  const handleLoadCoords = (item, e) => {
    e.stopPropagation()
    onLoadCoords && onLoadCoords({ x: item.x, y: item.y, z: item.z, t: item.t })
  }

  const handleClear = () => {
    if (confirmClear) { onClear(); setConfirmClear(false); setSelected(null) }
    else setConfirmClear(true)
  }

  const exportCSV = () => {
    if (!history.length) return
    const header = 'Timestamp,X,Y,Z,Time,Temperature_K,Model\n'
    const rows = history.map(h =>
      `"${h.timestamp}",${h.x},${h.y},${h.z},${h.t},${h.predicted_temperature},"${h.model}"`
    ).join('\n')
    const blob = new Blob([header + rows], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a'); a.href = url
    a.download = `aerotwin-predictions-${Date.now()}.csv`; a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="card">
      <div className="card-header">
        <h2 className="card-title">
          <svg className="card-title-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/>
            <polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/>
          </svg>
          Prediction History
          {history.length > 0 && (
            <span className="badge badge-blue" style={{marginLeft:6}}>{history.length}</span>
          )}
        </h2>
        <div className="card-actions">
          {history.length > 0 && (
            <>
              <button className="btn btn-ghost" onClick={exportCSV} title="Export CSV">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
                CSV
              </button>
              <button
                className={`btn btn-ghost ${confirmClear ? 'btn-danger' : ''}`}
                onClick={handleClear}
                title={confirmClear ? 'Confirm clear' : 'Clear history'}
                style={{color: confirmClear ? 'var(--red)' : undefined}}
              >
                {confirmClear ? 'Confirm?' : 'Clear'}
              </button>
            </>
          )}
        </div>
      </div>

      <div className="history-list">
        {history.length === 0 ? (
          <div className="history-empty">
            No predictions yet. Switch to Live mode and click Predict.
          </div>
        ) : (
          [...history].reverse().map((item) => (
            <div
              key={item.timestamp}
              className={`history-item ${selected === item.timestamp ? 'selected' : ''}`}
              onClick={() => handleSelect(item)}
            >
              <div>
                <div className="history-item-temp">{item.predicted_temperature.toFixed(2)} K</div>
                <div className="history-item-coords">
                  x={item.x.toFixed(2)} y={item.y.toFixed(2)} z={item.z.toFixed(2)} t={item.t.toFixed(2)}
                </div>
              </div>
              <div style={{display:'flex', flexDirection:'column', alignItems:'flex-end', gap:4}}>
                <div className="history-item-time">{item.timestamp.slice(11,19)}</div>
                <button
                  className="btn btn-secondary"
                  style={{padding:'2px 8px', fontSize:'0.68rem'}}
                  onClick={(e) => handleLoadCoords(item, e)}
                  title="Load these coordinates"
                >
                  Load
                </button>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  )
}
