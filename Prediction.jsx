import { useState, useCallback } from 'react'
import { Zap, AlertTriangle } from 'lucide-react'
import { predictIREffectiveness } from '../api/predictionApi'
import { useAsync } from '../hooks/useAsync'
import { fetchAvailableModels } from '../api/predictionApi'
import PageHeader from '../components/layout/PageHeader'
import CoordinateInput from '../components/prediction/CoordinateInput'
import PredictionResults from '../components/prediction/PredictionResults'
import ScientificLimitations from '../components/common/ScientificLimitations'
import LoadingSpinner from '../components/common/LoadingSpinner'
import ErrorState from '../components/common/ErrorState'

const EMPTY_ROW = () => ({ x: '', y: '' })

export default function Prediction() {
  const { data: modelsMap, loading: modelsLoading, error: modelsError } =
    useAsync(fetchAvailableModels)

  const [selectedModel, setSelectedModel] = useState('br1_combined')
  const [rows, setRows]                   = useState([EMPTY_ROW()])
  const [result, setResult]               = useState(null)
  const [predLoading, setPredLoading]     = useState(false)
  const [predError, setPredError]         = useState(null)

  // Coordinate row handlers
  const handleChange = useCallback((i, field, value) => {
    setRows((prev) => {
      const next = [...prev]
      next[i] = { ...next[i], [field]: value }
      return next
    })
  }, [])

  const handleAdd    = useCallback(() => setRows((prev) => [...prev, EMPTY_ROW()]), [])
  const handleRemove = useCallback((i) => setRows((prev) => prev.filter((_, idx) => idx !== i)), [])

  // Predict
  const handlePredict = async () => {
    setPredError(null)
    setResult(null)

    const coords = rows.map((r) => ({
      x_over_D: parseFloat(r.x),
      y_over_D:  parseFloat(r.y),
    }))

    const invalid = coords.filter((c) => isNaN(c.x_over_D) || isNaN(c.y_over_D))
    if (invalid.length) {
      setPredError(`${invalid.length} row(s) contain non-numeric values. Please fix before predicting.`)
      return
    }

    setPredLoading(true)
    try {
      const res = await predictIREffectiveness(selectedModel, coords)
      setResult(res)
    } catch (err) {
      setPredError(err?.message ?? 'Prediction request failed.')
    } finally {
      setPredLoading(false)
    }
  }

  if (modelsLoading) return <LoadingSpinner message="Loading available models…" />
  if (modelsError)   return <ErrorState message={modelsError} />

  const modelIds = Object.keys(modelsMap ?? {})

  return (
    <div className="space-y-8">
      <PageHeader
        title="IR Effectiveness Prediction"
        description="Predict film-cooling effectiveness η at dimensionless (x/D, y/D) coordinates."
      />

      <div className="grid lg:grid-cols-[380px_1fr] gap-6 items-start">
        {/* Input panel */}
        <div className="space-y-5">
          {/* Model selector */}
          <div className="card space-y-3">
            <h2 className="text-sm font-semibold text-slate-300">Model</h2>
            <div>
              <label className="text-xs text-slate-400 mb-1 block">Model ID</label>
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                className="select"
              >
                {modelIds.map((id) => (
                  <option key={id} value={id}>{id}</option>
                ))}
              </select>
            </div>

            {/* Model info pill */}
            {modelsMap?.[selectedModel] && (() => {
              const m = modelsMap[selectedModel]
              return (
                <div className="text-xs space-y-1 border-t border-surface-border pt-3">
                  <div className="flex justify-between">
                    <span className="text-slate-500">Architecture</span>
                    <span className="text-slate-300 text-right max-w-[60%] text-right">{m.architecture}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Blowing ratio</span>
                    <span className="text-slate-300">BR={m.blowing_ratio}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Test R²</span>
                    <span className="font-mono text-accent">{m.metrics?.test_r2?.toFixed(4) ?? '—'}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Validation status</span>
                    <span>
                      {m.is_val_selected
                        ? <span className="badge-green">Val-selected</span>
                        : <span className="badge-yellow">Test-best</span>}
                    </span>
                  </div>
                </div>
              )
            })()}
          </div>

          {/* Coordinate inputs */}
          <div className="card space-y-3">
            <h2 className="text-sm font-semibold text-slate-300">Coordinates</h2>
            <CoordinateInput
              rows={rows}
              onChange={handleChange}
              onAdd={handleAdd}
              onRemove={handleRemove}
            />
          </div>

          {/* Predict button */}
          <button
            onClick={handlePredict}
            disabled={predLoading}
            className="btn-primary w-full justify-center"
          >
            <Zap size={15} />
            {predLoading ? 'Predicting…' : 'Predict'}
          </button>

          {/* Input validation error */}
          {predError && (
            <div className="error-banner">
              <AlertTriangle size={15} className="shrink-0 mt-0.5" />
              <p>{predError}</p>
            </div>
          )}
        </div>

        {/* Results panel */}
        <div>
          {predLoading && <LoadingSpinner message="Running inference…" />}
          {!predLoading && result && <PredictionResults result={result} />}
          {!predLoading && !result && !predError && (
            <div className="card flex flex-col items-center justify-center py-20 text-slate-500 text-sm gap-2">
              <Zap size={28} className="text-slate-700" />
              <p>Enter coordinates and click Predict.</p>
              <p className="text-xs text-slate-600">Results will appear here.</p>
            </div>
          )}
        </div>
      </div>

      <ScientificLimitations />
    </div>
  )
}
