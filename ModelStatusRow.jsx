import { CheckCircle, Circle } from 'lucide-react'
import { modelLabel, fmtR2 } from '../../utils/format'

export default function ModelStatusRow({ model }) {
  const r2    = model.test_metrics?.r2
  const br    = model.blowing_ratio
  const isFourier = model.is_fourier
  const isVal = model.is_val_selected

  return (
    <div className="flex items-center justify-between py-3 border-b border-surface-border last:border-0">
      <div className="flex items-center gap-3">
        <CheckCircle size={14} className="text-emerald-400 shrink-0" />
        <div>
          <span className="text-sm text-slate-200">{modelLabel(model.model_id)}</span>
          <div className="flex gap-1.5 mt-0.5 flex-wrap">
            <span className="badge-blue">BR={br}</span>
            {isFourier && <span className="badge-gray">Fourier</span>}
            {isVal
              ? <span className="badge-green">Val-selected</span>
              : <span className="badge-yellow">Test-best</span>}
          </div>
        </div>
      </div>
      <div className="text-right">
        <p className="text-sm font-mono text-accent">R²={fmtR2(r2)}</p>
        <p className="text-xs text-slate-500">{model.n_parameters?.toLocaleString()} params</p>
      </div>
    </div>
  )
}
