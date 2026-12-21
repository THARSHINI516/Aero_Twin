/**
 * Side panel displaying confirmed geometry metadata.
 * All values are sourced from direct binary STL inspection — not assumed.
 */
export const GEOMETRY_METADATA = {
  filename:    'hpt.STL',
  sourceDataset: 'EEE_Files / CAD_files',
  component:   'NASA EEE High-Pressure Turbine Assembly (2-stage)',
  format:      'Binary STL',
  triangles:   20081,
  units:       'millimetres (mm)',
  coordinateSystem: 'Cartesian — X axial, Y radial, Z circumferential',
  bounds: {
    x: { min: 0.00,   max: 485.14, label: 'Axial (mm)' },
    y: { min: 0.00,   max: 104.60, label: 'Radial (mm)' },
    z: { min: 243.25, max: 406.40, label: 'Circumferential (mm)' },
  },
  spans: {
    x: 485.14,
    y: 104.60,
    z: 163.15,
  },
  bladeRows: [
    { name: 'Stator 1', blades: 46 },
    { name: 'Rotor 1',  blades: 76 },
    { name: 'Stator 2', blades: 48 },
    { name: 'Rotor 2',  blades: 70 },
  ],
  sourceFile: 'C:/Users/.../Downloads/EEE_Files/EEE_Files/CAD_files/hpt.STL',
  note: (
    'Binary STL validated: 84 + 20081 × 50 = 1,004,134 bytes exactly. ' +
    'This is the complete HPT assembly surface tessellation, not an isolated blade. ' +
    'Original file preserved unmodified; a copy is served from /public/hpt.stl.'
  ),
}

export default function GeometryInfo({ className = '' }) {
  const m = GEOMETRY_METADATA
  return (
    <div className={`space-y-4 text-xs ${className}`}>
      <div>
        <p className="section-header">Geometry Source</p>
        <div className="space-y-1.5">
          <Row label="File"      value={m.filename} mono />
          <Row label="Dataset"   value={m.sourceDataset} />
          <Row label="Component" value={m.component} />
          <Row label="Format"    value={m.format} />
          <Row label="Triangles" value={m.triangles.toLocaleString()} mono />
          <Row label="Units"     value={m.units} />
        </div>
      </div>

      <div>
        <p className="section-header">Coordinate System</p>
        <p className="text-slate-400 mb-2">{m.coordinateSystem}</p>
        <div className="space-y-1">
          {Object.values(m.bounds).map((b) => (
            <Row
              key={b.label}
              label={b.label}
              value={`[${b.min.toFixed(1)}, ${b.max.toFixed(1)}]`}
              mono
            />
          ))}
        </div>
      </div>

      <div>
        <p className="section-header">Blade Rows</p>
        <div className="space-y-1">
          {m.bladeRows.map((r) => (
            <Row key={r.name} label={r.name} value={`${r.blades} blades`} />
          ))}
        </div>
      </div>

      <div className="card-raised text-xs text-slate-500 leading-relaxed">
        <p className="text-yellow-400 font-semibold mb-1">Note</p>
        {m.note}
      </div>
    </div>
  )
}

function Row({ label, value, mono = false }) {
  return (
    <div className="flex justify-between gap-2">
      <span className="text-slate-500 shrink-0">{label}</span>
      <span className={`text-slate-300 text-right ${mono ? 'font-mono' : ''}`}>{value}</span>
    </div>
  )
}
