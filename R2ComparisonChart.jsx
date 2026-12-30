import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, ReferenceLine, Cell,
} from 'recharts'
import { modelLabel } from '../../utils/format'

const CustomTooltip = ({ active, payload }) => {
  if (!active || !payload?.length) return null
  const { name, r2, mae } = payload[0].payload
  return (
    <div className="card-raised text-xs space-y-1 shadow-xl">
      <p className="font-semibold text-slate-200">{name}</p>
      <p className="text-accent">R² = {r2?.toFixed(4) ?? '—'}</p>
      <p className="text-slate-400">MAE = {mae?.toFixed(6) ?? '—'}</p>
    </div>
  )
}

/**
 * Horizontal bar chart comparing R² across models.
 * @param {{ models: Array }} props  Array of model summary objects from /analytics/overview
 */
export default function R2ComparisonChart({ models }) {
  if (!models?.length) return null

  const data = models.map((m) => ({
    name: modelLabel(m.model_id),
    r2:   m.test_metrics?.r2  ?? 0,
    mae:  m.test_metrics?.mae ?? 0,
    isValSelected: m.is_val_selected,
  }))

  return (
    <div className="card">
      <h3 className="text-sm font-semibold text-slate-300 mb-4">Test R² by Model</h3>
      <ResponsiveContainer width="100%" height={200}>
        <BarChart data={data} layout="vertical" margin={{ left: 8, right: 20, top: 0, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#1e2d4a" horizontal={false} />
          <XAxis type="number" domain={[-0.1, 1]} tick={{ fill: '#94a3b8', fontSize: 11 }}
            tickLine={false} axisLine={{ stroke: '#1e2d4a' }} />
          <YAxis type="category" dataKey="name" width={190} tick={{ fill: '#94a3b8', fontSize: 10 }}
            tickLine={false} axisLine={false} />
          <Tooltip content={<CustomTooltip />} cursor={{ fill: 'rgba(56,189,248,0.07)' }} />
          <ReferenceLine x={0} stroke="#475569" />
          <Bar dataKey="r2" radius={[0, 4, 4, 0]}>
            {data.map((entry, i) => (
              <Cell key={i} fill={entry.isValSelected ? '#38bdf8' : '#7dd3fc'} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <p className="text-xs text-slate-500 mt-2">
        Brighter bars = validation-selected models. R² &lt; 0 means worse than a constant predictor.
      </p>
    </div>
  )
}
