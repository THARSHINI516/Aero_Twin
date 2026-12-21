/**
 * Blade heat prediction API helpers.
 */
import apiClient from './axios'

export async function fetchBladeHeatPredictions() {
  const { data } = await apiClient.get('/api/v1/analytics/blade-heat-predictions')
  return data.data ?? {}
}

/**
 * Fetch per-triangle heatmap data for one blade.
 * Returns { twall: Float32Array, tmin, tmax } or null.
 */
export async function fetchBladeHeatmap(bladeKey) {
  try {
    const { data } = await apiClient.get(`/api/v1/analytics/heatmap/${bladeKey}`)
    if (!data.data?.available) return null
    return {
      twall: new Float32Array(data.data.twall),
      tmin:  data.data.tmin,
      tmax:  data.data.tmax,
      note:  data.data.note,
    }
  } catch {
    return null
  }
}
