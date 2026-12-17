/**
 * Prediction API helpers.
 *
 * Wraps:
 *   POST /api/v1/prediction/ir-effectiveness
 *   GET  /api/v1/prediction/models
 */

import apiClient from './axios'

const BASE = '/api/v1/prediction'

/**
 * Predict film-cooling effectiveness η for a list of (x/D, y/D) coordinates.
 *
 * @param {string}   modelId     Registered model ID (e.g. "br1_combined")
 * @param {Array<{x_over_D: number, y_over_D: number}>} coordinates
 * @returns {Promise<import('./types').IRPredictionResponse>}
 */
export async function predictIREffectiveness(modelId, coordinates) {
  const { data } = await apiClient.post(`${BASE}/ir-effectiveness`, {
    model_id: modelId,
    coordinates,
  })
  return data
}

/**
 * Fetch the registry of all available IR effectiveness models.
 *
 * @returns {Promise<Record<string, import('./types').IRModelMeta>>}
 */
export async function fetchAvailableModels() {
  const { data } = await apiClient.get(`${BASE}/models`)
  return data.data?.models ?? {}
}
