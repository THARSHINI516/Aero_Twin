/**
 * Compact metric card used on the Dashboard.
 *
 * @param {{ label: string, value: string|number, sub?: string, icon?: React.ReactNode, accent?: boolean }} props
 */
export default function MetricCard({ label, value, sub, icon, accent = false }) {
  return (
    <div className={`metric-card ${accent ? 'border-accent/40' : ''}`}>
      <div className="flex items-center justify-between">
        <span className="metric-label">{label}</span>
        {icon && <span className={`${accent ? 'text-accent' : 'text-slate-500'}`}>{icon}</span>}
      </div>
      <span className={`metric-value ${accent ? 'text-accent' : ''}`}>{value}</span>
      {sub && <span className="metric-sub">{sub}</span>}
    </div>
  )
}
