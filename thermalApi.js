/**
 * Thermal data readiness API helpers.
 *
 * Wraps:
 *   GET /api/v1/analytics/thermal-status
 */

import apiClient from './axios'

/**
 * Fetch thermal data extraction status for the 3D viewer.
 * Returns the mapping feasibility report and per-blade-row temperature stats.
 */
export async function fetchThermalStatus() {
  const { data } = await apiClient.get('/api/v1/analytics/thermal-status')
  return data.data ?? {}
}
