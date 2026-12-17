/**
 * Configured Axios instance for the AeroTwin FastAPI backend.
 *
 * Base URL is read from VITE_API_BASE_URL env var.
 * During local development the Vite proxy forwards /api → localhost:8000,
 * so the env var can be left unset.
 */

import axios from 'axios'

const baseURL = import.meta.env.VITE_API_BASE_URL ?? ''

const apiClient = axios.create({
  baseURL,
  timeout: 30_000,
  headers: {
    'Content-Type': 'application/json',
    Accept: 'application/json',
  },
})

// Request interceptor — attach any auth headers here in future
apiClient.interceptors.request.use(
  (config) => config,
  (error) => Promise.reject(error),
)

// Response interceptor — normalise error shape
apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    const status  = error.response?.status
    const detail  = error.response?.data?.detail ?? error.response?.data?.error
    const message =
      typeof detail === 'string'
        ? detail
        : typeof detail === 'object'
        ? detail.error ?? JSON.stringify(detail)
        : error.message ?? 'Unknown error'

    return Promise.reject({ status, message, raw: error })
  },
)

export default apiClient
