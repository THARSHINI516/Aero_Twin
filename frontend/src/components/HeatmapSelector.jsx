/**
 * HeatmapSelector – Attractive pattern cards for selecting demo heatmap.
 */
import React from 'react'

const PATTERNS = [
  {
    id: 'gradient',
    name: 'Axial + Spanwise',
    desc: 'Combined axial and spanwise gradient',
    swatch: 'linear-gradient(90deg, #ff4400, #ffcc00, #00cc00, #00ccff, #0033ff)',
  },
  {
    id: 'leading_edge',
    name: 'Leading Edge Hot',
    desc: 'Higher temperature at leading edge',
    swatch: 'linear-gradient(90deg, #ff2200, #ff6600, #ffcc00, #00ccff)',
  },
  {
    id: 'tip',
    name: 'Tip Heating',
    desc: 'Increasing temperature toward blade tip',
    swatch: 'linear-gradient(180deg, #ff4400, #ffcc00, #00cc00, #0033ff)',
  },
  {
    id: 'pressure_side',
    name: 'Pressure Side',
    desc: 'Gradient from suction to pressure side',
    swatch: 'linear-gradient(90deg, #0033ff, #00ccff, #00cc00, #ffcc00)',
  },
]

export default function HeatmapSelector({ selected, onChange }) {
  return (
    <div className="card">
      <div className="card-header">
        <h2 className="card-title">
          <svg className="card-title-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <rect x="2" y="3" width="20" height="14" rx="2"/><line x1="8" y1="21" x2="16" y2="21"/><line x1="12" y1="17" x2="12" y2="21"/>
          </svg>
          Heatmap Pattern
        </h2>
        <span className="badge badge-yellow">Demo</span>
      </div>
      <div className="pattern-grid">
        {PATTERNS.map(p => (
          <div
            key={p.id}
            className={`pattern-card ${selected === p.id ? 'selected' : ''}`}
            onClick={() => onChange(p.id)}
          >
            <div className="pattern-card-swatch" style={{ background: p.swatch }} />
            <div className="pattern-card-name">{p.name}</div>
            <div className="pattern-card-desc">{p.desc}</div>
          </div>
        ))}
      </div>
      <div style={{padding:'0 10px 10px', fontSize:'0.68rem', color:'var(--muted-2)'}}>
        ⓘ Demo patterns are analytical. Not real CFD measurements.
      </div>
    </div>
  )
}
