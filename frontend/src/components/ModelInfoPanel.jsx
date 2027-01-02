/**
 * ModelInfoPanel – PINN architecture, training data and validation info.
 * All information is factual and verified from the actual project.
 */
import React from 'react'

export default function ModelInfoPanel() {
  return (
    <div style={{display:'flex', flexDirection:'column', gap:10}}>
      {/* Architecture */}
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            <svg className="card-title-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/>
              <path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/>
            </svg>
            PINN Architecture
          </h2>
          <span className="badge badge-blue">R² = 0.9961</span>
        </div>
        <div className="info-row"><span className="info-row-label">Model type</span><span className="info-row-value accent">Physics-Informed Neural Network</span></div>
        <div className="info-row"><span className="info-row-label">Layers</span><span className="info-row-value">4 → 64 → 64 → 64 → 1</span></div>
        <div className="info-row"><span className="info-row-label">Activation</span><span className="info-row-value">tanh (smooth, differentiable)</span></div>
        <div className="info-row"><span className="info-row-label">Parameters</span><span className="info-row-value">8,705</span></div>
        <div className="info-row"><span className="info-row-label">Input</span><span className="info-row-value accent">X, Y, Z, Time ∈ [0,1]</span></div>
        <div className="info-row"><span className="info-row-label">Output</span><span className="info-row-value accent">Temperature (K)</span></div>
        <div className="info-row"><span className="info-row-label">T range</span><span className="info-row-value">277 – 380 K (synthetic domain)</span></div>
        <div className="info-row"><span className="info-row-label">Checkpoint</span><span className="info-row-value green">pinn_model.pt · loaded</span></div>
      </div>

      {/* Physics */}
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            <svg className="card-title-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M18 20V10"/><path d="M12 20V4"/><path d="M6 20v-6"/>
            </svg>
            Heat Equation
          </h2>
        </div>
        <div style={{padding:'10px 14px'}}>
          <div style={{
            background:'var(--panel-2)', border:'1px solid var(--border)',
            borderRadius:8, padding:'10px 14px', fontFamily:'var(--font-mono)',
            fontSize:'0.8rem', color:'var(--accent-2)', lineHeight:1.7, marginBottom:10
          }}>
            <div>∂T/∂t = α (∂²T/∂x² + ∂²T/∂y² + ∂²T/∂z²)</div>
            <div style={{color:'var(--muted)', fontSize:'0.7rem', marginTop:4}}>
              α = 0.05 (dimensionless demo value)
            </div>
          </div>
          <div className="info-row"><span className="info-row-label">PDE residual (mean|f|)</span><span className="info-row-value green">0.0974</span></div>
          <div className="info-row"><span className="info-row-label">Baseline residual</span><span className="info-row-value red">4.4213</span></div>
          <div className="info-row"><span className="info-row-label">PINN improvement</span><span className="info-row-value accent">45× lower residual</span></div>
          <div className="info-row"><span className="info-row-label">Differentiation</span><span className="info-row-value">PyTorch Autograd</span></div>
        </div>
      </div>

      {/* Training data */}
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            <svg className="card-title-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/>
              <path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>
            </svg>
            Training Data
          </h2>
          <span className="badge badge-yellow">Synthetic</span>
        </div>
        <div className="info-row"><span className="info-row-label">Source</span><span className="info-row-value yellow">Synthetic analytical solution</span></div>
        <div className="info-row"><span className="info-row-label">Domain</span><span className="info-row-value">Unit cube [0,1]³ × [0,1]</span></div>
        <div className="info-row"><span className="info-row-label">Points</span><span className="info-row-value">20,000 supervised + collocation</span></div>
        <div className="info-row"><span className="info-row-label">Real turbine data</span><span className="info-row-value red">Not used in training</span></div>
        <div style={{padding:'8px 14px'}}>
          <div style={{
            background:'rgba(255,209,102,0.06)', border:'1px solid rgba(255,209,102,0.2)',
            borderRadius:6, padding:'8px 10px', fontSize:'0.72rem', color:'var(--yellow)', lineHeight:1.6
          }}>
            ⚠ This PINN was trained on synthetic heat-equation data in a dimensionless
            unit cube. It has not been validated against real turbine measurements.
            EEE-HPT CFD temperatures (1079–1706 K) are outside the model's trained domain.
          </div>
        </div>
      </div>
    </div>
  )
}
