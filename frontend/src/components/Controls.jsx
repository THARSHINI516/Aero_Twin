import React from 'react'

/**
 * Controls – Week 1 sample input panel.
 *
 * The user can pick sample X, Y, Z and Time values which will later be
 * sent to the Python prediction backend. In Week 1 the backend is NOT
 * connected, so the "Predict" button shows a placeholder message.
 */

export default function Controls({ values, onChange }) {
  const fields = [
    { key: 'x', label: 'X (position)', min: 0, max: 1, step: 0.01 },
    { key: 'y', label: 'Y (position)', min: 0, max: 1, step: 0.01 },
    { key: 'z', label: 'Z (position)', min: 0, max: 1, step: 0.01 },
    { key: 't', label: 'Time', min: 0, max: 1, step: 0.01 },
  ]

  return (
    <div className="controls-card">
      <h2 className="card-title">Prediction Controls</h2>
      {fields.map((f) => (
        <div className="control-row" key={f.key}>
          <label>
            <span>{f.label}</span>
            <span>{values[f.key].toFixed(2)}</span>
          </label>
          <input
            type="range"
            min={f.min}
            max={f.max}
            step={f.step}
            value={values[f.key]}
            onChange={(e) =>
              onChange({ ...values, [f.key]: parseFloat(e.target.value) })
            }
          />
        </div>
      ))}
      <div className="readout">
        Predicted temperature: <strong>not available (backend not connected in Week 1)</strong>
      </div>
    </div>
  )
}
