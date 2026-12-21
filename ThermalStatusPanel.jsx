/**
 * ThermalStatusPanel — shows real NASA EEE-HPT temperature data extraction status.
 *
 * Displays:
 *   - Per-blade-row extraction results (from actual LOAD files)
 *   - SURFDATA extraction result
 *   - Mapping feasibility status (PARTIALLY_READY)
 *   - Mapping blockers
 *
 * Does NOT display a spatial heatmap or any synthetic temperature values.
 */

import { CheckCircle, Clock, AlertTriangle, Database, Thermometer } from 'lucide-react'

function StatusBadge({ status }) {
  if (status === 'READY') return <span className="badge-green">READY</span>
  if (status === 'PARTIALLY_READY') return <span className="badge-yellow">PARTIALLY READY</span>
  return <span className="badge-red">NOT READY</span>
}

function TRow({ br }) {
  return (
    <tr className="border-b border-surface-border/50 hover:bg-surface-raised/40">
      <td className="table-cell font-mono text-xs text-accent">{br.blade_row_name}</td>
      <td className="table-cell">{br.n_points}</td>
      <td className="table-cell font-mono text-xs">{br.twall_min_K?.toFixed(1)}</td>
      <td className="table-cell font-mono text-xs">{br.twall_max_K?.toFixed(1)}</td>
      <td className="table-cell font-mono text-xs">{br.twall_mean_K?.toFixed(1)}</td>
      <td className="table-cell font-mono text-xs">{br.twall_std_K?.toFixed(2)}</td>
    </tr>
  )
}

export default function ThermalStatusPanel({ status, loading, error }) {
  if (loading) {
    return (
      <div className="card-raised text-xs text-slate-400 py-4 text-center">
        Loading thermal data status…
      </div>
    )
  }

  if (error || !status) {
    return (
      <div className="card-raised text-xs space-y-1">
        <div className="flex items-center gap-2">
          <Database size={13} className="text-slate-500" />
          <span className="text-slate-400 font-semibold">Temperature Data</span>
        </div>
        <p className="text-slate-500 italic">
          {error ? `Could not load thermal status: ${error}` : 'No thermal status available.'}
        </p>
      </div>
    )
  }

  const { blade_rows = [], surfdata, mapping_status, mapping_blockers = [] } = status

  return (
    <div className="space-y-3">
      {/* Mapping status header */}
      <div className="card-raised">
        <div className="flex items-center justify-between mb-2">
          <div className="flex items-center gap-2">
            <Thermometer size={13} className="text-accent" />
            <span className="text-slate-300 font-semibold text-xs">Temperature Mapping</span>
          </div>
          <StatusBadge status={mapping_status} />
        </div>
        <p className="text-xs text-slate-500 leading-relaxed">
          {status.mapping_status_reason}
        </p>
      </div>

      {/* Per-blade-row LOAD extraction table */}
      {blade_rows.length > 0 && (
        <div className="card overflow-x-auto">
          <div className="flex items-center gap-2 mb-2">
            <CheckCircle size={12} className="text-emerald-400" />
            <p className="text-xs font-semibold text-slate-300">
              LOAD Files Extracted ({blade_rows.length} blade rows)
            </p>
          </div>
          <table className="w-full text-left">
            <thead>
              <tr className="border-b border-surface-border">
                <th className="table-header">Blade Row</th>
                <th className="table-header">Points</th>
                <th className="table-header">Min K</th>
                <th className="table-header">Max K</th>
                <th className="table-header">Mean K</th>
                <th className="table-header">Std K</th>
              </tr>
            </thead>
            <tbody>
              {blade_rows.map((br) => <TRow key={br.blade_row_index} br={br} />)}
            </tbody>
          </table>
          <p className="text-xs text-slate-600 mt-2">
            Adiabatic wall — Twall = Tadb on all rows (no film cooling modelled).
          </p>
        </div>
      )}

      {/* SURFDATA result */}
      {surfdata && (
        <div className="card-raised text-xs space-y-1">
          <div className="flex items-center gap-2 mb-1">
            <CheckCircle size={12} className="text-emerald-400" />
            <span className="text-slate-300 font-semibold">SURFDATA.plt Extracted</span>
          </div>
          <div className="grid grid-cols-2 gap-x-4 gap-y-0.5 text-slate-400">
            <span>Source</span><span className="font-mono text-slate-300">{surfdata.source}</span>
            <span>Airfoil zone nodes</span><span className="text-slate-300">{surfdata.airfoil_zone_nodes?.toLocaleString()}</span>
            <span>Twall range</span>
            <span className="font-mono text-accent">
              [{surfdata.twall_min_K?.toFixed(1)}, {surfdata.twall_max_K?.toFixed(1)}] K
            </span>
          </div>
        </div>
      )}

      {/* Mapping blockers */}
      {mapping_blockers.length > 0 && (
        <div className="card-raised text-xs space-y-1">
          <div className="flex items-center gap-2 mb-1">
            <Clock size={12} className="text-yellow-400" />
            <span className="text-yellow-300 font-semibold">Mapping Blockers</span>
          </div>
          <ul className="space-y-1 text-slate-500">
            {mapping_blockers.map((b, i) => (
              <li key={i} className="flex items-start gap-1.5">
                <span className="text-yellow-600 mt-0.5 shrink-0">•</span>
                {b}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}
