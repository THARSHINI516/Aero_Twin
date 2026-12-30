import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, ReferenceLine,
} from 'recharts'
import { stageBadgeClass, stageLabel } from '../../utils/format'

const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null
  const d = payload[0].payload
  return (
    <div className="card-raised text-xs space-y-1 shadow-xl min-w-[180px]">
      <p className="font-semibold text-slate-200 truncate">{d.label}</p>
      <p className="text-slate-400">{d.architecture}</p>
      {d.test_r2 != null && <p className="text-accent">R² = {d.test_r2.toFixed(4)}</p>}
      {d.test_mae != null && <p className="text-sky-300">MAE = {d.test_mae.toFixed(6)}</p>}
      <span className={stageBadgeClass(d.stage)}>{stageLabel(d.stage)}</span>
    </div>
  )
}

/**
 * Line chart showing R² progression across experiment stages.
 * @param {{ stages: Array }} props
 */
export default function ExperimentProgressChart({ stages }) {
  if (!stages?.length) return null

  const data = stages
    .filter((s) => s.test_r2 != null)
    .map((s, i) => ({ ...s, index: i + 1 }))

  if (!data.length) return (
    <p className="text-xs text-slate-500 italic">No R² values recorded for these stages.</p>
  )

  return (
    <div className="card">
      <h3 className="text-sm font-semibold text-slate-300 mb-4">R² Progression</h3>
      <ResponsiveContainer width="100%" height={220}>
        <LineChart data={data} margin={{ left: 0, right: 16, top: 8, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#1e2d4a" />
          <XAxis dataKey="index" tick={{ fill: '#94a3b8', fontSize: 11 }}
            tickLine={false} axisLine={{ stroke: '#1e2d4a' }}
            label={{ value: 'Experiment stage', position: 'insideBottom', offset: -2, fill: '#64748b', fontSize: 10 }} />
          <YAxis domain={['auto', 'auto']} tick={{ fill: '#94a3b8', fontSize: 11 }}
            tickLine={false} axisLine={false} />
          <Tooltip content={<CustomTooltip />} />
          <ReferenceLine y={0} stroke="#475569" strokeDasharray="4 2" />
          <Line
            type="monotone"
            dataKey="test_r2"
            stroke="#38bdf8"
            strokeWidth={2}
            dot={{ fill: '#38bdf8', r: 4 }}
            activeDot={{ r: 6, fill: '#7dd3fc' }}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}
