/**
 * Analytics API helpers.
 *
 * Wraps:
 *   GET /api/v1/analytics/overview
 *   GET /api/v1/analytics/ir-effectiveness
 *   GET /api/v1/analytics/training-history/{model_id}
 */

import apiClient from './axios'

const BASE = '/api/v1/analytics'

/**
 * Fetch the high-level dashboard overview.
 * Returns { models: [...], aggregate: { n_models, best_r2, best_mae, blowing_ratios_covered } }
 */
export async function fetchOverview() {
  const { data } = await apiClient.get(`${BASE}/overview`)
  return data.data ?? {}
}

/**
 * Fetch the detailed IR effectiveness comparison table.
 * Returns { comparison: [...] }
 */
export async function fetchIRComparison() {
  const { data } = await apiClient.get(`${BASE}/ir-effectiveness`)
  return data.data ?? {}
}

/**
 * Fetch the experiment progression history for one model.
 * @param {string} modelId
 */
export async function fetchTrainingHistory(modelId) {
  const { data } = await apiClient.get(`${BASE}/training-history/${modelId}`)
  return data.data ?? {}
}
