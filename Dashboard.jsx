import { Activity, Layers, TrendingUp, Gauge } from 'lucide-react'
import { useAsync } from '../hooks/useAsync'
import { fetchOverview } from '../api/analyticsApi'
import PageHeader from '../components/layout/PageHeader'
import MetricCard from '../components/common/MetricCard'
import ModelStatusRow from '../components/dashboard/ModelStatusRow'
import R2ComparisonChart from '../components/charts/R2ComparisonChart'
import MAEComparisonChart from '../components/charts/MAEComparisonChart'
import CFDBenchmarkSection from '../components/charts/CFDBenchmarkChart'
import ScientificLimitations from '../components/common/ScientificLimitations'
import LoadingSpinner from '../components/common/LoadingSpinner'
import ErrorState from '../components/common/ErrorState'
import { fmtR2, fmt } from '../utils/format'

export default function Dashboard() {
  const { data, loading, error, refetch } = useAsync(fetchOverview)

  if (loading) return <LoadingSpinner message="Loading dashboard…" />
  if (error)   return <ErrorState message={error} onRetry={refetch} />

  const { models = [], aggregate = {} } = data ?? {}

  return (
    <div className="space-y-8">
      <PageHeader
        title="AeroTwin Dashboard"
        description="Physics-Informed Neural Networks for IR film-cooling effectiveness — data-driven interpolation, not physically validated."
      />

      {/* KPI row */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <MetricCard
          label="IR Models"
          value={aggregate.n_models ?? '—'}
          sub="trained and registered"
          icon={<Layers size={16} />}
          accent
        />
        <MetricCard
          label="Blowing Ratios"
          value={aggregate.blowing_ratios_covered?.join(', ') ?? '—'}
          sub="BR=1 and BR=2 datasets"
          icon={<Activity size={16} />}
        />
        <MetricCard
          label="Best Test R²"
          value={fmtR2(aggregate.best_r2)}
          sub="BR=1 Fourier (not val-selected)"
          icon={<TrendingUp size={16} />}
          accent
        />
        <MetricCard
          label="Best Test MAE"
          value={fmt(aggregate.best_mae, 6)}
          sub="dimensionless η"
          icon={<Gauge size={16} />}
        />
      </div>

      {/* Charts row */}
      <div className="grid md:grid-cols-2 gap-4">
        <R2ComparisonChart models={models} />
        <MAEComparisonChart models={models} />
      </div>

      {/* Model status list */}
      <div className="card">
        <h2 className="text-sm font-semibold text-slate-300 mb-1">Model Registry</h2>
        <p className="text-xs text-slate-500 mb-4">
          All registered IR effectiveness models with current status.
        </p>
        {models.map((m) => (
          <ModelStatusRow key={m.model_id} model={m} />
        ))}
      </div>

      {/* Training domain info */}
      <div className="card">
        <h2 className="text-sm font-semibold text-slate-300 mb-3">Training Domain</h2>
        <div className="grid grid-cols-2 gap-4 text-sm">
          {models.map((m) => (
            <div key={m.model_id} className="card-raised">
              <p className="font-mono text-xs text-accent mb-2">{m.model_id}</p>
              <div className="space-y-1 text-xs">
                <div className="flex justify-between">
                  <span className="text-slate-500">x/D range</span>
                  <span className="font-mono text-slate-300">
                    [{m.training_domain?.x_D?.[0]}, {m.training_domain?.x_D?.[1]}]
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">y/D range</span>
                  <span className="font-mono text-slate-300">
                    [{m.training_domain?.y_D?.[0]}, {m.training_domain?.y_D?.[1]}]
                  </span>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* CFD Benchmark — Week 4 deliverable */}
      <div className="card">
        <CFDBenchmarkSection />
      </div>

      {/* Scientific limitations */}
      <ScientificLimitations />
    </div>
  )
}
