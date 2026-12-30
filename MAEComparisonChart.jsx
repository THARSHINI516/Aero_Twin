import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, Cell,
} from 'recharts'
import { modelLabel } from '../../utils/format'

const CustomTooltip = ({ active, payload }) => {
  if (!active || !payload?.length) return null
  const { name, mae, rmse } = payload[0].payload
  return (
    <div className="card-raised text-xs space-y-1 shadow-xl">
      <p className="font-semibold text-slate-200">{name}</p>
      <p className="text-emerald-400">MAE = {mae?.toFixed(6) ?? '—'}</p>
      <p className="text-slate-400">RMSE = {rmse?.toFixed(6) ?? '—'}</p>
    </div>
  )
}

export default function MAEComparisonChart({ models }) {
  if (!models?.length) return null

  const data = models.map((m) => ({
    name: modelLabel(m.model_id),
    mae:  m.test_metrics?.mae  ?? 0,
    rmse: m.test_metrics?.rmse ?? 0,
    isValSelected: m.is_val_selected,
  }))

  return (
    <div className="card">
      <h3 className="text-sm font-semibold text-slate-300 mb-4">Test MAE by Model</h3>
      <ResponsiveContainer width="100%" height={200}>
        <BarChart data={data} layout="vertical" margin={{ left: 8, right: 20, top: 0, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#1e2d4a" horizontal={false} />
          <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 11 }}
            tickLine={false} axisLine={{ stroke: '#1e2d4a' }} />
          <YAxis type="category" dataKey="name" width={190} tick={{ fill: '#94a3b8', fontSize: 10 }}
            tickLine={false} axisLine={false} />
          <Tooltip content={<CustomTooltip />} cursor={{ fill: 'rgba(52,211,153,0.07)' }} />
          <Bar dataKey="mae" radius={[0, 4, 4, 0]}>
            {data.map((entry, i) => (
              <Cell key={i} fill={entry.isValSelected ? '#34d399' : '#6ee7b7'} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <p className="text-xs text-slate-500 mt-2">Lower is better. Units: dimensionless η.</p>
    </div>
  )
}
