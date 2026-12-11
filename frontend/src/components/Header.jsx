import React from 'react'

// Application header with the project title.
export default function Header() {
  return (
    <header className="app-header">
      <div className="logo-dot" />
      <div>
        <h1>AeroTwin – Turbine Blade Digital Twin</h1>
        <span className="subtitle">
          Turbine Blade Temperature Prediction &amp; 3D Visualization
        </span>
      </div>
    </header>
  )
}
