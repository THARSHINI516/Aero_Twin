/**
 * Blade heat prediction API helpers.
 */
import apiClient from './axios'

export async function fetchBladeHeatPredictions() {
  const { data } = await apiClient.get('/api/v1/analytics/blade-heat-predictions')
  return data.data ?? {}
}
