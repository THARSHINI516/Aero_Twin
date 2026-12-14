import React, { useState } from 'react'
import TurbineViewer from '../components/TurbineViewer.jsx'
import Controls from '../components/Controls.jsx'

/**
 * Dashboard – main layout (mid-review version).
 * Left: 3D turbine with heatmap. Right: controls + info.
 */
export default function Dashboard() {
  const [values, setValues] = useState({ x: 0.5, y: 0.5, z: 0.5, t: 0.0 })
  const [heatmapMode, setHeatmapMode] = useState('gradient')

  return (
    <div className="dashboard">
      <TurbineViewer heatmapMode={heatmapMode} />
      <div className="side-column">
        <Controls values={values} onChange={setValues} />

        {/* Heatmap mode selector */}
        <div className="controls-card">
          <h2 className="card-title">Heatmap Pattern</h2>
          {[
            { id: 'gradient',       label: 'Axial + Spanwise Gradient' },
            { id: 'leading_edge',   label: 'Leading-Edge Hot' },
            { id: 'tip',            label: 'Tip Heating' },
            { id: 'pressure_side',  label: 'Pressure Side' },
            { id: 'uniform',        label: 'Uniform High' },
          ].map(opt => (
            <div key={opt.id} style={{ padding: '6px 14px' }}>
              <label style={{ display: 'flex', alignItems: 'center',
                              gap: 8, cursor: 'pointer', fontSize: '0.85rem' }}>
                <input
                  type="radio"
                  name="heatmap"
                  value={opt.id}
                  checked={heatmapMode === opt.id}
                  onChange={() => setHeatmapMode(opt.id)}
                  style={{ accentColor: 'var(--accent)' }}
                />
                {opt.label}
              </label>
            </div>
          ))}
        </div>

        <div className="info-card">
          <h2 className="card-title">About this visualisation</h2>
          <p>
            The blade mesh is coloured by normalised wall temperature
            (Blue = cool · Red = hot) using a Blue→Cyan→Green→Yellow→Red
            gradient — the standard engineering heatmap for turbine
            thermal analysis.
          </p>
          <p>
            Colour patterns shown are physically-motivated demo functions.
            When the backend API is connected, they will be replaced by
            live PINN predictions from the trained model.
          </p>
          <p>
            Dataset: EEE-HPT-2_Stage CFD results contain
            X, Y, Z + StaticTemperature[K] + WallTemperature[K]
            (4 surface PLT files, 19 CSV blade sections loaded).
          </p>
        </div>
      </div>
    </div>
  )
}
