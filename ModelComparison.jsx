import { useAsync } from '../hooks/useAsync'
import { fetchIRComparison } from '../api/analyticsApi'
import PageHeader from '../components/layout/PageHeader'
import R2ComparisonChart from '../components/charts/R2ComparisonChart'
import MAEComparisonChart from '../components/charts/MAEComparisonChart'
import ScientificLimitations from '../components/common/ScientificLimitations'
import LoadingSpinner from '../components/common/LoadingSpinner'
import ErrorState from '../components/common/ErrorState'
import { fmtR2, fmt } from '../utils/format'

function ArchitectureCell({ arch }) {
  return (
    <div className="text-xs space-y-0.5">
      <p className="text-slate-200">{arch.activation?.toUpperCase()} · {arch.hidden_dims?.length} layers × {arch.hidden_dims?.[0]}</p>
      {arch.is_fourier && (
        <span className="badge-blue">Fourier {arch.fourier_dim}D</span>
      )}
      <p className="text-slate-500">{arch.n_parameters?.toLocaleString()} params</p>
    </div>
  )
}

function DomainCell({ domain }) {
  return (
    <div className="text-xs font-mono space-y-0.5">
      <p className="text-slate-300">
        x/D [{domain?.x_D_range?.[0]}, {domain?.x_D_range?.[1]}]
      </p>
      <p className="text-slate-300">
        y/D [{domain?.y_D_range?.[0]}, {domain?.y_D_range?.[1]}]
      </p>
    </div>
  )
}

export default function ModelComparison() {
  const { data, loading, error, refetch } = useAsync(fetchIRComparison)

  if (loading) return <LoadingSpinner message="Loading comparison data…" />
  if (error)   return <ErrorState message={error} onRetry={refetch} />

  const rows = data?.comparison ?? []

  // Build a shape compatible with the chart components
  const chartModels = rows.map((r) => ({
    model_id:      r.model_id,
    is_val_selected: r.training?.is_val_selected,
    is_fourier:    r.architecture?.is_fourier,
    test_metrics:  r.test_metrics,
    n_parameters:  r.architecture?.n_parameters,
  }))

  return (
    <div className="space-y-8">
      <PageHeader
        title="Model Comparison"
        description="Side-by-side comparison of all registered IR effectiveness models. Validation-selected models are highlighted."
      />

      {/* Legend */}
      <div className="flex flex-wrap gap-4 text-xs text-slate-400">
        <span className="flex items-center gap-1.5"><span className="badge-green">Val-selected</span> Best validation loss model — preferred for deployment.</span>
        <span className="flex items-center gap-1.5"><span className="badge-yellow">Test-best</span> Best observed test metric — potential test-set optimism.</span>
      </div>

      {/* Charts */}
      <div className="grid md:grid-cols-2 gap-4">
        <R2ComparisonChart models={chartModels} />
        <MAEComparisonChart models={chartModels} />
      </div>

      {/* Full comparison table */}
      <div className="card overflow-x-auto">
        <h2 className="text-sm font-semibold text-slate-300 mb-4">All Metrics</h2>
        <table className="w-full text-left">
          <thead>
            <tr className="border-b border-surface-border">
              <th className="table-header">Model</th>
              <th className="table-header">BR</th>
              <th className="table-header">Architecture</th>
              <th className="table-header">Epoch</th>
              <th className="table-header">Val Loss</th>
              <th className="table-header">Test MAE</th>
              <th className="table-header">Test RMSE</th>
              <th className="table-header">Test R²</th>
              <th className="table-header">Status</th>
              <th className="table-header">Domain</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.model_id} className="border-b border-surface-border/50 hover:bg-surface-raised/40 align-top">
                <td className="table-cell font-mono text-accent">{row.model_id}</td>
                <td className="table-cell">{row.blowing_ratio}</td>
                <td className="table-cell"><ArchitectureCell arch={row.architecture} /></td>
                <td className="table-cell">{row.training?.best_epoch ?? '—'}</td>
                <td className="table-cell font-mono text-xs">
                  {row.training?.val_loss != null ? row.training.val_loss.toExponential(3) : '—'}
                </td>
                <td className="table-cell font-mono text-emerald-400">{fmt(row.test_metrics?.mae, 6)}</td>
                <td className="table-cell font-mono">{fmt(row.test_metrics?.rmse, 6)}</td>
                <td className="table-cell font-mono text-accent font-semibold">{fmtR2(row.test_metrics?.r2)}</td>
                <td className="table-cell">
                  {row.training?.is_val_selected
                    ? <span className="badge-green">Val-selected</span>
                    : <span className="badge-yellow">Test-best</span>}
                </td>
                <td className="table-cell"><DomainCell domain={row.training_domain} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Scientific note per model */}
      <div className="space-y-3">
        <h2 className="text-sm font-semibold text-slate-300">Scientific Notes</h2>
        {rows.map((row) => (
          <div key={row.model_id} className="card-raised text-xs">
            <span className="font-mono text-accent">{row.model_id}</span>
            <p className="text-slate-400 mt-1">{row.scientific_note}</p>
          </div>
        ))}
      </div>

      <ScientificLimitations />
    </div>
  )
}
