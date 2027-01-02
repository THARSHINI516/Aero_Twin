/**
 * TemperatureChart – SVG-based prediction history chart.
 * Shows temperature over prediction number and time-axis chart.
 */
import React, { useMemo } from 'react'

function LineChart({ data, width=340, height=140, color='#2d9cdb' }) {
  if (!data || data.length < 2) {
    return <div className="chart-empty">Need at least 2 predictions to draw chart.</div>
  }
  const pad = { top:12, right:12, bottom:28, left:42 }
  const W = width - pad.left - pad.right
  const H = height - pad.top - pad.bottom

  const minV = Math.min(...data.map(d=>d.v))
  const maxV = Math.max(...data.map(d=>d.v))
  const range = maxV - minV || 1

  const pts = data.map((d, i) => ({
    x: pad.left + (i/(data.length-1)) * W,
    y: pad.top + (1-(d.v-minV)/range) * H,
    v: d.v,
    label: d.label,
  }))

  const pathD = pts.map((p,i)=>`${i===0?'M':'L'}${p.x},${p.y}`).join(' ')

  // Y-axis ticks
  const yTicks = 4
  const yTickVals = Array.from({length:yTicks+1}, (_,i) => minV + (range*i/yTicks))

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg">
      {/* Grid lines */}
      {yTickVals.map((v,i) => {
        const y = pad.top + (1-(v-minV)/range)*H
        return (
          <g key={i}>
            <line x1={pad.left} y1={y} x2={pad.left+W} y2={y}
              stroke="#1a2a42" strokeWidth="1" strokeDasharray="3,3" />
            <text x={pad.left-4} y={y+3} textAnchor="end" fill="#6a85a8"
              fontSize="9" fontFamily="JetBrains Mono, monospace">
              {v.toFixed(1)}
            </text>
          </g>
        )
      })}

      {/* Y axis label */}
      <text x="10" y={height/2} fill="#6a85a8" fontSize="9"
        textAnchor="middle" transform={`rotate(-90,10,${height/2})`}>T (K)</text>

      {/* X axis ticks */}
      {pts.map((p,i) => (
        i % Math.max(1,Math.floor(pts.length/5)) === 0 &&
        <text key={i} x={p.x} y={height-6} textAnchor="middle" fill="#6a85a8" fontSize="9">
          #{i+1}
        </text>
      ))}

      {/* Line */}
      <path d={pathD} fill="none" stroke={color} strokeWidth="2" strokeLinejoin="round" />

      {/* Area */}
      <path d={`${pathD} L${pts[pts.length-1].x},${pad.top+H} L${pts[0].x},${pad.top+H} Z`}
        fill={color} fillOpacity="0.07" />

      {/* Dots */}
      {pts.map((p,i) => (
        <g key={i}>
          <circle cx={p.x} cy={p.y} r={4} fill="#070d1a" stroke={color} strokeWidth="1.5" />
          <title>{p.label}: {p.v.toFixed(2)} K</title>
        </g>
      ))}
    </svg>
  )
}

export default function TemperatureChart({ history }) {
  const chartData = useMemo(() =>
    history.map((h,i) => ({
      v: h.predicted_temperature,
      label: `#${i+1} (${h.timestamp?.slice(11,19)||''})`
    })),
  [history])

  const timeData = useMemo(() =>
    history.map(h => ({ v: h.predicted_temperature, label: `t=${h.t?.toFixed(2)}` })),
  [history])

  return (
    <div className="card">
      <div className="card-header">
        <h2 className="card-title">
          <svg className="card-title-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>
          </svg>
          Temperature Charts
        </h2>
        <span className="badge badge-blue">{history.length} pts</span>
      </div>

      <div className="chart-container">
        <div style={{fontSize:'0.72rem', color:'var(--muted)', marginBottom:6}}>
          Prediction history (K)
        </div>
        <div className="chart-area">
          <LineChart data={chartData} color="#2d9cdb" />
        </div>
      </div>

      <hr className="section-divider" style={{margin:'0 14px'}} />

      <div className="chart-container">
        <div style={{fontSize:'0.72rem', color:'var(--muted)', marginBottom:6}}>
          Temperature vs Time input
        </div>
        <div className="chart-area">
          {history.length >= 2
            ? <LineChart data={timeData} color="#56cfb2" />
            : <div className="chart-empty">Need 2+ predictions with varying t input.</div>
          }
        </div>
      </div>
    </div>
  )
}
