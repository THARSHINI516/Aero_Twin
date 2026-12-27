import { useState } from 'react'
import { useAsync } from '../hooks/useAsync'
import { fetchTrainingHistory } from '../api/analyticsApi'
import PageHeader from '../components/layout/PageHeader'
import ExperimentProgressChart from '../components/charts/ExperimentProgressChart'
import ScientificLimitations from '../components/common/ScientificLimitations'
import LoadingSpinner from '../components/common/LoadingSpinner'
import ErrorState from '../components/common/ErrorState'
import EmptyState from '../components/common/EmptyState'
import { stageBadgeClass, stageLabel, fmtR2, fmt } from '../utils/format'

const MODEL_IDS = ['br1_combined', 'br1_fourier', 'br2_fourier']

function HistoryTable({ stages }) {
  if (!stages?.length) return <EmptyState message="No experiment stages recorded." />
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left">
        <thead>
          <tr className="border-b border-surface-border">
            <th className="table-header">Stage</th>
            <th className="table-header">Label</th>
            <th className="table-header">Architecture</th>
            <th className="table-header">Epoch</th>
            <th className="table-header">Test R²</th>
            <th className="table-header">Test MAE</th>
            <th className="table-header">Note</th>
          </tr>
        </thead>
        <tbody>
          {stages.map((s, i) => (
            <tr key={i} className="border-b border-surface-border/50 hover:bg-surface-raised/40 align-top">
              <td className="table-cell">
                <span className={stageBadgeClass(s.stage)}>{stageLabel(s.stage)}</span>
              </td>
              <td className="table-cell text-slate-200 max-w-[160px]">{s.label}</td>
              <td className="table-cell font-mono text-xs text-slate-300">{s.architecture}</td>
              <td className="table-cell">{s.epoch ?? '—'}</td>
              <td className="table-cell font-mono text-accent font-semibold">{fmtR2(s.test_r2)}</td>
              <td className="table-cell font-mono text-emerald-400">{fmt(s.test_mae, 6)}</td>
              <td className="table-cell text-slate-400 text-xs max-w-[220px] whitespace-normal">{s.note}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function HistorySection({ modelId }) {
  const { data, loading, error, refetch } = useAsync(
    () => fetchTrainingHistory(modelId),
    [modelId],
  )

  if (loading) return <LoadingSpinner message={`Loading history for ${modelId}…`} />
  if (error)   return <ErrorState message={error} onRetry={refetch} />

  const { registered_model, experiment_stages = [] } = data ?? {}

  return (
    <div className="space-y-4">
      {/* Registered model summary */}
      {registered_model && (
        <div className="card-raised grid grid-cols-2 md:grid-cols-4 gap-3 text-xs">
          <div>
            <span className="text-slate-500">Registered model</span>
            <p className="font-mono text-accent">{registered_model.model_id}</p>
          </div>
          <div>
            <span className="text-slate-500">Blowing ratio</span>
            <p className="text-slate-200">BR={registered_model.blowing_ratio}</p>
          </div>
          <div>
            <span className="text-slate-500">Test R²</span>
            <p className="font-mono text-accent">{fmtR2(registered_model.test_r2)}</p>
          </div>
          <div>
            <span className="text-slate-500">Test MAE</span>
            <p className="font-mono text-sky-300">{fmt(registered_model.test_mae, 6)}</p>
          </div>
          <div className="col-span-2 md:col-span-4">
            <span className="text-slate-500">Architecture</span>
            <p className="text-slate-300">{registered_model.architecture}</p>
          </div>
        </div>
      )}

      {/* R² progression chart */}
      <ExperimentProgressChart stages={experiment_stages} />

      {/* Stage table */}
      <div className="card">
        <h3 className="text-sm font-semibold text-slate-300 mb-3">
          Experiment Stages ({experiment_stages.length})
        </h3>
        <HistoryTable stages={experiment_stages} />
      </div>
    </div>
  )
}

export default function ExperimentHistory() {
  const [activeModel, setActiveModel] = useState('br1_combined')

  return (
    <div className="space-y-8">
      <PageHeader
        title="Experiment History"
        description="Ordered training progression: baseline → improvement experiments → optimisation stages."
      />

      {/* Model tabs */}
      <div className="flex gap-2 flex-wrap">
        {MODEL_IDS.map((id) => (
          <button
            key={id}
            onClick={() => setActiveModel(id)}
            className={activeModel === id ? 'btn-primary' : 'btn-secondary'}
          >
            {id}
          </button>
        ))}
      </div>

      {/* Content */}
      <HistorySection key={activeModel} modelId={activeModel} />

      <ScientificLimitations />
    </div>
  )
}
