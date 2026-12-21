/**
 * Temperature legend component — prepared for future thermal data integration.
 *
 * Currently displays a "not yet integrated" state because:
 *   • The EEE-HPT SURFDATA.plt / .szplt files contain wall temperature data
 *     but require a custom TDV112 binary parser not yet implemented.
 *   • The IR effectiveness models are trained on a flat-plate geometry and
 *     cannot be mapped to the HPT 3-D blade geometry without a justified
 *     geometric transformation.
 *   • No synthetic or random temperature values are generated.
 *
 * When real thermal data is integrated, replace `data` prop with an object:
 *   { min: number, max: number, unit: 'K'|'°C', colormap: string[] }
 */

import { Thermometer } from 'lucide-react'

export default function TemperatureLegend({ data = null }) {
  if (!data) {
    return (
      <div className="card-raised text-xs space-y-2">
        <div className="flex items-center gap-2">
          <Thermometer size={14} className="text-slate-500" />
          <span className="text-slate-400 font-semibold">Temperature Field</span>
        </div>
        <p className="text-slate-500 italic leading-relaxed">
          Temperature mapping not yet integrated — geometry viewer only.
        </p>
        <div className="text-slate-600 space-y-0.5 leading-relaxed">
          <p>EEE-HPT wall temperature data (1574–1586 K, confirmed from LOAD files)</p>
          <p>is available but requires a TDV112 binary parser to extract from</p>
          <p>SURFDATA.plt files. No temperature values are fabricated.</p>
        </div>
      </div>
    )
  }

  // Future: render a gradient bar when real thermal data is wired up
  return (
    <div className="card-raised text-xs space-y-2">
      <div className="flex items-center gap-2">
        <Thermometer size={14} className="text-accent" />
        <span className="text-slate-300 font-semibold">Wall Temperature</span>
      </div>
      <div className="flex items-center gap-2">
        <div
          className="h-3 flex-1 rounded"
          style={{
            background: `linear-gradient(to right, ${data.colormap?.join(', ') ?? '#0ea5e9, #f97316, #ef4444'})`,
          }}
        />
      </div>
      <div className="flex justify-between text-slate-400">
        <span className="font-mono">{data.min} {data.unit}</span>
        <span className="font-mono">{data.max} {data.unit}</span>
      </div>
    </div>
  )
}
