/**
 * MeshValidationPanel — displays mesh generation metadata and matching results.
 */

import { CheckCircle, AlertTriangle, Info } from 'lucide-react'

const BLADE_INFO = [
  {
    key: 'Stator_1',
    file: 'stator1.stl',
    source: 'hpt_stage1_rotor.igs',
    note: 'Mislabelled — file named "rotor" contains Stator 1',
    triangles: 79202,
    units: 'inches × 25.4',
    meanMm: 0.46,
    maxMm: 1.33,
    pct5mm: 100,
    colour: 'text-sky-300',
    dot: '#38bdf8',
  },
  {
    key: 'Rotor_1',
    file: 'rotor1.stl',
    source: 'hpt_stage1_vane.igs',
    note: 'Mislabelled — file named "vane" contains Rotor 1',
    triangles: 79202,
    units: 'inches × 25.4',
    meanMm: 0.20,
    maxMm: 0.46,
    pct5mm: 100,
    colour: 'text-emerald-300',
    dot: '#34d399',
  },
  {
    key: 'Stator_2',
    file: 'stator2.stl',
    source: 'hpt_stage2_vane.IGS',
    note: 'Correctly labelled, SolidWorks 2016 mm',
    triangles: 158404,
    units: 'mm (SolidWorks frame)',
    meanMm: 1.15,
    maxMm: 3.78,
    pct5mm: 100,
    colour: 'text-amber-300',
    dot: '#f59e0b',
  },
  {
    key: 'Rotor_2',
    file: 'rotor2.stl',
    source: 'hpt_stage2_rotor.IGS',
    note: 'Correctly labelled, SolidWorks 2016 mm',
    triangles: 158404,
    units: 'mm (SolidWorks frame)',
    meanMm: 0.26,
    maxMm: 0.61,
    pct5mm: 100,
    colour: 'text-rose-300',
    dot: '#f87171',
  },
]

export default function MeshValidationPanel({ compact = false }) {
  return (
    <div className="space-y-3 text-xs">
      <div className="flex items-center gap-2">
        <CheckCircle size={13} className="text-emerald-400" />
        <span className="text-slate-300 font-semibold text-sm">
          Blade Meshes — All Validated
        </span>
      </div>

      <p className="text-slate-500 leading-relaxed">
        Generated from individual IGES NURBS surfaces using pyiges + geomdl (delta=0.005).
        100% of LOAD surface points match within 5mm for all four blade rows.
      </p>

      {/* Warning about label swap */}
      <div className="warning-banner py-2">
        <AlertTriangle size={12} className="shrink-0 mt-0.5 text-yellow-400" />
        <p>
          <strong>Stage 1 label swap:</strong> The NASA IGES files have swapped filenames.
          "hpt_stage1_rotor.igs" contains Stator 1; "hpt_stage1_vane.igs" contains Rotor 1.
          Corrected in mesh generation — verified from X-axis coordinate ranges.
        </p>
      </div>

      {/* Per-blade table */}
      <div className="card overflow-x-auto">
        <table className="w-full text-left">
          <thead>
            <tr className="border-b border-surface-border">
              <th className="table-header">Blade Row</th>
              <th className="table-header">Triangles</th>
              <th className="table-header">Mean dist</th>
              <th className="table-header">Max dist</th>
              <th className="table-header">Within 5mm</th>
            </tr>
          </thead>
          <tbody>
            {BLADE_INFO.map((b) => (
              <tr key={b.key} className="border-b border-surface-border/50">
                <td className="table-cell">
                  <span className="flex items-center gap-1.5">
                    <span className="w-2 h-2 rounded-full" style={{ background: b.dot }} />
                    <span className={b.colour}>{b.key}</span>
                  </span>
                </td>
                <td className="table-cell font-mono">{b.triangles.toLocaleString()}</td>
                <td className="table-cell font-mono text-accent">{b.meanMm.toFixed(2)} mm</td>
                <td className="table-cell font-mono">{b.maxMm.toFixed(2)} mm</td>
                <td className="table-cell">
                  <span className="badge-green">{b.pct5mm}%</span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {!compact && (
        <div className="info-banner py-2">
          <Info size={12} className="shrink-0 mt-0.5" />
          <p>
            No temperature colouring applied. Heatmap requires validated spatial mapping
            (coordinate transformation confirmed; thermal heatmap not yet activated).
          </p>
        </div>
      )}
    </div>
  )
}
