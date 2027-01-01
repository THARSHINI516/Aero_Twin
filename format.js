/**
 * Formatting utilities for numeric metrics and labels.
 */

/** Format a floating-point metric to a fixed number of significant figures. */
export function fmt(value, decimals = 4) {
  if (value == null || !isFinite(value)) return '—'
  return value.toFixed(decimals)
}

/** Format as a percentage with one decimal place. */
export function fmtPct(value) {
  if (value == null || !isFinite(value)) return '—'
  return `${(value * 100).toFixed(1)}%`
}

/** Format R² — show sign and 4 decimal places. */
export function fmtR2(value) {
  if (value == null || !isFinite(value)) return '—'
  return value.toFixed(4)
}

/** Abbreviated number: 83073 → "83.1 K" */
export function fmtParam(n) {
  if (n == null) return '—'
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)} M`
  if (n >= 1_000)     return `${(n / 1_000).toFixed(1)} K`
  return String(n)
}

/** Model ID → human label */
export function modelLabel(modelId) {
  const map = {
    br1_combined: 'BR=1  6×128 (val-selected)',
    br1_fourier:  'BR=1  Fourier 4×128 (test-best)',
    br2_fourier:  'BR=2  Fourier 4×128 (val-selected)',
  }
  return map[modelId] ?? modelId
}

/** Stage slug → badge label */
export function stageLabel(stage) {
  const map = {
    baseline:     'Baseline',
    improvement:  'Improvement',
    optimisation: 'Optimisation',
  }
  return map[stage] ?? stage
}

/** Stage → Tailwind badge class */
export function stageBadgeClass(stage) {
  const map = {
    baseline:     'badge-gray',
    improvement:  'badge-blue',
    optimisation: 'badge-green',
  }
  return map[stage] ?? 'badge-gray'
}
