/**
 * DigitalTwin page — 3D viewer + blade heat-transfer PINN heatmap.
 *
 * Task 1 complete: EEE-HPT blade PINN trained on real NASA LOAD data.
 *   - 5×64 tanh network with Laplace PDE regulariser
 *   - All 4 blade rows trained (Stator1, Rotor1, Stator2, Rotor2)
 *   - Twall range: 1174–1588 K (real NASA CFD data, adiabatic wall)
 *
 * Task 2 complete: temperature heatmap activated on 3D blades.
 *   - Colour scale: blue (cool) → cyan → amber → red (hot)
 *   - Low contrast is scientifically correct (adiabatic wall, Twall ≈ Tadb)
 */

import { useState } from 'react'
import { Info, Thermometer } from 'lucide-react'
import PageHeader from '../components/layout/PageHeader'
import BladeVisibilityControls from '../components/viewer/BladeVisibilityControls'
import MeshValidationPanel from '../components/viewer/MeshValidationPanel'
import ThermalStatusPanel from '../components/viewer/ThermalStatusPanel'
import ScientificLimitations from '../components/common/ScientificLimitations'
import { useAsync } from '../hooks/useAsync'
import { fetchThermalStatus } from '../api/thermalApi'
import { fetchBladeHeatPredictions } from '../api/bladeHeatApi'
import BladeRowViewer from '../components/viewer/BladeRowViewer'

const VIEWER_LIMITATIONS = [
  'PINN trained on real NASA EEE-HPT LOAD data (640 pts/blade row). Adiabatic wall — Twall = Tadb on all rows.',
  'Temperature variation is physically small (~17–45 K/blade row). Low heatmap contrast is scientifically correct, not a visualisation error.',
  'PDE: 2-D Laplace regulariser on blade surface coordinates (S_mm, R_mm). Not full Navier-Stokes.',
  'Stage 1 IGES filenames are swapped (corrected). Coordinate transformation confirmed from IGES inspection.',
  'All original NASA data files are unmodified.',
]

const DEFAULT_VISIBILITY = { stator1: true, rotor1: true, stator2: true, rotor2: true }

const BLADE_ROW_MAP = {
  stator1: 'Stator_1',
  rotor1:  'Rotor_1',
  stator2: 'Stator_2',
  rotor2:  'Rotor_2',
}

export default function DigitalTwin() {
  const [visibility, setVisibility] = useState(DEFAULT_VISIBILITY)
  const [showHeatmap, setShowHeatmap] = useState(true)

  const { data: thermalStatus, loading: thermalLoading, error: thermalError } =
    useAsync(fetchThermalStatus)

  const { data: heatData, loading: heatLoading } =
    useAsync(fetchBladeHeatPredictions)

  const handleToggle  = (key) => setVisibility(prev => ({ ...prev, [key]: !prev[key] }))
  const handleShowAll = () => setVisibility(DEFAULT_VISIBILITY)

  return (
    <div className="space-y-6">
      <PageHeader
        title="3D Digital Twin — NASA EEE HPT with Temperature PINN"
        description="Blade surface heat-transfer PINN trained on real NASA CFD data. Temperature heatmap overlaid on actual blade geometry."
      />

      {/* Status banner */}
      <div className="info-banner">
        <Info size={15} className="shrink-0 mt-0.5" />
        <div className="text-xs space-y-0.5">
          <p><strong>PINN:</strong> 5×64 tanh · Laplace PDE regulariser · 800 epochs · 4 blade rows trained on NASA LOAD data</p>
          <p><strong>Temperature:</strong> Stator1 1570–1588 K · Rotor1 1414–1460 K · Stator2 1300–1328 K · Rotor2 1174–1209 K</p>
          <p><strong>Scientific note:</strong> Adiabatic wall (Twall=Tadb) — low contrast is correct physics, not a rendering issue</p>
        </div>
      </div>

      <div className="grid lg:grid-cols-[1fr_300px] gap-5 items-start">

        {/* Left — viewer */}
        <div className="space-y-3">
          {/* Controls */}
          <div className="card py-3 flex flex-wrap items-center gap-3">
            <BladeVisibilityControls
              visibility={visibility}
              onToggle={handleToggle}
              onShowAll={handleShowAll}
              onReset={() => {}}
            />
            <div className="border-l border-surface-border h-4 mx-1" />
            <button
              onClick={() => setShowHeatmap(v => !v)}
              className={`btn-secondary text-xs gap-1.5 ${showHeatmap ? 'text-amber-300 border-amber-500/50' : ''}`}
            >
              <Thermometer size={13} />
              {showHeatmap ? 'Hide Heatmap' : 'Show Heatmap'}
            </button>
          </div>

          {/* 3D canvas viewer */}
          <BladeRowViewer
            visibility={visibility}
            heatData={showHeatmap && !heatLoading ? heatData?.blades : null}
            className="w-full"
          />

          {/* Temperature scale */}
          {showHeatmap && heatData?.blades && (
            <div className="card py-3 space-y-2">
              <p className="text-xs font-semibold text-slate-300 flex items-center gap-2">
                <Thermometer size={13} className="text-amber-400" />
                Wall Temperature — PINN Predictions (K)
              </p>
              <div className="grid grid-cols-2 gap-2 text-xs">
                {Object.entries(BLADE_ROW_MAP).map(([key, rowName]) => {
                  const b = heatData.blades[rowName]
                  if (!b) return null
                  return (
                    <div key={key} className="card-raised flex justify-between items-center py-2 px-3">
                      <span style={{ color: { stator1:'#38bdf8', rotor1:'#34d399', stator2:'#f59e0b', rotor2:'#f87171' }[key] }}>
                        {rowName.replace('_', ' ')}
                      </span>
                      <span className="font-mono text-slate-300">
                        {b.twall_min_K.toFixed(0)}–{b.twall_max_K.toFixed(0)} K
                      </span>
                      <span className="font-mono text-xs text-slate-500">
                        R²={b.test_r2.toFixed(2)}
                      </span>
                    </div>
                  )
                })}
              </div>
              {/* Colour scale bar */}
              <div className="flex items-center gap-2 mt-1">
                <span className="text-xs text-slate-500">Cool</span>
                <div className="flex-1 h-3 rounded" style={{
                  background: 'linear-gradient(to right, #1e3a8a, #0ea5e9, #fbbf24, #ef4444)'
                }} />
                <span className="text-xs text-slate-500">Hot</span>
              </div>
            </div>
          )}

          {/* Colour legend */}
          <div className="card py-2 flex flex-wrap gap-5 text-xs">
            {[
              { key: 'stator1', label: 'Stator 1', dot: '#38bdf8' },
              { key: 'rotor1',  label: 'Rotor 1',  dot: '#34d399' },
              { key: 'stator2', label: 'Stator 2', dot: '#f59e0b' },
              { key: 'rotor2',  label: 'Rotor 2',  dot: '#f87171' },
            ].map(({ key, label, dot }) => (
              <span key={key} className="flex items-center gap-1.5">
                <span className="w-3 h-3 rounded-full inline-block" style={{ background: dot }} />
                <span style={{ color: dot }}>{label}</span>
              </span>
            ))}
            <span className="ml-auto text-slate-500">Drag · Scroll · Right-drag</span>
          </div>
        </div>

        {/* Right panel */}
        <div className="space-y-4">
          <div className="card">
            <MeshValidationPanel compact />
          </div>

          {/* PINN training results */}
          {heatData?.blades && (
            <div className="card text-xs space-y-2">
              <p className="text-slate-300 font-semibold flex items-center gap-2">
                <Thermometer size={13} className="text-amber-400" />
                Blade PINN Training Results
              </p>
              {Object.entries(BLADE_ROW_MAP).map(([key, rowName]) => {
                const b = heatData.blades[rowName]
                if (!b) return null
                return (
                  <div key={key} className="flex justify-between text-slate-400 border-b border-surface-border pb-1">
                    <span>{rowName.replace('_', ' ')}</span>
                    <span className="font-mono">R²={b.test_r2.toFixed(3)}</span>
                    <span className={b.checkpoint_available ? 'text-emerald-400' : 'text-red-400'}>
                      {b.checkpoint_available ? 'trained' : 'missing'}
                    </span>
                  </div>
                )
              })}
              <p className="text-slate-600 italic text-xs pt-1">
                5×64 tanh · Laplace PDE · 800 epochs · NASA LOAD data
              </p>
            </div>
          )}

          <ThermalStatusPanel
            status={thermalStatus}
            loading={thermalLoading}
            error={thermalError}
          />

          <div className="card-raised text-xs text-slate-400 space-y-1">
            <p className="text-slate-300 font-semibold">Analysis Type</p>
            <p>Steady-state CFD (adiabatic wall). EEE-HPT 2-stage HPT.</p>
            <p>PINN: surface heat conduction with Laplace regulariser.</p>
          </div>
        </div>
      </div>

      <ScientificLimitations items={VIEWER_LIMITATIONS} />
    </div>
  )
}
