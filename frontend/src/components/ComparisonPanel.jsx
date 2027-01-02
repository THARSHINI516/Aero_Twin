/**
 * ComparisonPanel – Compare PINN predictions at two coordinate points.
 * Both points are sent to the real /predict endpoint.
 */
import React, { useState } from 'react'

const DEFAULT_A = { x:0.25, y:0.5, z:0.5, t:0.0 }
const DEFAULT_B = { x:0.75, y:0.5, z:0.5, t:0.0 }

function CoordInput({ label, values, onChange }) {
  return (
    <div className="comparison-point">
      <div className="comparison-point-label">{label}</div>
      {['x','y','z','t'].map(ax => (
        <div key={ax} style={{display:'flex', justifyContent:'space-between', alignItems:'center', marginBottom:4}}>
          <span style={{fontSize:'0.72rem', color:'var(--muted)', width:14, fontWeight:700}}>{ax.toUpperCase()}</span>
          <input
            type="number" min="0" max="1" step="0.05"
            value={values[ax]}
            onChange={e => onChange({...values, [ax]: parseFloat(e.target.value)||0})}
            style={{width:64, fontSize:'0.78rem', fontFamily:'var(--font-mono)',
              background:'var(--panel)', border:'1px solid var(--border-2)',
              borderRadius:4, padding:'2px 5px', color:'var(--accent-2)', outline:'none', textAlign:'right'}}
          />
        </div>
      ))}
    </div>
  )
}

export default function ComparisonPanel({ mode }) {
  const [ptA, setPtA] = useState(DEFAULT_A)
  const [ptB, setPtB] = useState(DEFAULT_B)
  const [resultA, setResultA] = useState(null)
  const [resultB, setResultB] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const compare = async () => {
    if (mode !== 'live') { setError('Switch to Live mode to run comparisons.'); return }
    setError(null); setLoading(true); setResultA(null); setResultB(null)
    try {
      const [rA, rB] = await Promise.all([
        fetch('http://localhost:8000/predict', {
          method:'POST', headers:{'Content-Type':'application/json'},
          body: JSON.stringify({x:ptA.x, y:ptA.y, z:ptA.z, t:ptA.t})
        }).then(r=>r.json()),
        fetch('http://localhost:8000/predict', {
          method:'POST', headers:{'Content-Type':'application/json'},
          body: JSON.stringify({x:ptB.x, y:ptB.y, z:ptB.z, t:ptB.t})
        }).then(r=>r.json()),
      ])
      setResultA(rA); setResultB(rB)
    } catch(e) {
      setError('Backend unreachable. Check that uvicorn is running.')
    } finally { setLoading(false) }
  }

  const diff = resultA && resultB
    ? Math.abs(resultA.predicted_temperature - resultB.predicted_temperature)
    : null

  return (
    <div className="card">
      <div className="card-header">
        <h2 className="card-title">
          <svg className="card-title-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/>
          </svg>
          Point Comparison
        </h2>
        <span className={`badge ${mode==='live' ? 'badge-green' : 'badge-yellow'}`}>{mode}</span>
      </div>

      <div style={{padding:'10px 14px'}}>
        <div className="comparison-grid">
          <CoordInput label="Point A" values={ptA} onChange={setPtA} />
          <CoordInput label="Point B" values={ptB} onChange={setPtB} />

          {resultA && resultB && (
            <>
              <div className="comparison-point" style={{background:'rgba(45,156,219,0.05)', borderColor:'rgba(45,156,219,0.2)'}}>
                <div className="comparison-point-label">Result A</div>
                <div className="comparison-temp-val">{resultA.predicted_temperature.toFixed(2)}</div>
                <div style={{fontSize:'0.68rem', color:'var(--muted)'}}>K (synthetic)</div>
              </div>
              <div className="comparison-point" style={{background:'rgba(86,207,178,0.05)', borderColor:'rgba(86,207,178,0.2)'}}>
                <div className="comparison-point-label">Result B</div>
                <div className="comparison-temp-val" style={{color:'var(--accent-3)'}}>{resultB.predicted_temperature.toFixed(2)}</div>
                <div style={{fontSize:'0.68rem', color:'var(--muted)'}}>K (synthetic)</div>
              </div>
              <div className="comparison-diff-card">
                <div className="comparison-diff-label">Temperature Difference</div>
                <div className="comparison-diff-val">Δ {diff.toFixed(2)} K</div>
              </div>
            </>
          )}
        </div>

        {error && (
          <div style={{marginTop:8, fontSize:'0.75rem', color:'var(--red)',
            background:'rgba(255,77,77,0.07)', border:'1px solid rgba(255,77,77,0.2)',
            borderRadius:6, padding:'6px 10px'}}>
            {error}
          </div>
        )}

        <button
          className="btn btn-primary btn-full"
          style={{marginTop:10}}
          onClick={compare}
          disabled={loading}
        >
          {loading ? <><span className="spinner" style={{marginRight:6}} />Comparing…</> : 'Compare Points'}
        </button>
      </div>
    </div>
  )
}
