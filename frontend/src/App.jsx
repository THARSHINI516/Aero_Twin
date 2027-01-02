import React, { useState, useEffect, useCallback, useRef } from 'react'
import Header       from './components/Header.jsx'
import Dashboard    from './pages/Dashboard.jsx'

const STORAGE_KEY = 'aerotwin_history_v2'

function loadHistory() {
  try { return JSON.parse(localStorage.getItem(STORAGE_KEY)) || [] }
  catch { return [] }
}

export default function App() {
  const [mode,          setMode]          = useState('demo')
  const [backendStatus, setBackendStatus] = useState('checking')
  const [modelLoaded,   setModelLoaded]   = useState(false)
  const [history,       setHistory]       = useState(loadHistory)
  const [values,        setValues]        = useState({ x:0.5, y:0.5, z:0.5, t:0.0 })
  const [prediction,    setPrediction]    = useState(null)
  const [loading,       setLoading]       = useState(false)

  // Persist history
  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(history))
  }, [history])

  // Health check on mount
  useEffect(() => {
    const check = async () => {
      try {
        const r = await fetch('http://localhost:8000/health', { signal: AbortSignal.timeout(3000) })
        if (r.ok) {
          const d = await r.json()
          setBackendStatus('connected')
          setModelLoaded(d.model_loaded)
        } else { setBackendStatus('disconnected') }
      } catch { setBackendStatus('disconnected') }
    }
    check()
    const id = setInterval(check, 15000)
    return () => clearInterval(id)
  }, [])

  const handleStatusChange = useCallback((status, model) => {
    setBackendStatus(status)
    setModelLoaded(model)
  }, [])

  const handlePredict = useCallback(async () => {
    if (loading) return
    setLoading(true)
    try {
      const r = await fetch('http://localhost:8000/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ x: values.x, y: values.y, z: values.z, t: values.t }),
        signal: AbortSignal.timeout(8000),
      })
      if (!r.ok) throw new Error(`HTTP ${r.status}`)
      const data = await r.json()
      const record = {
        ...data,
        x: values.x, y: values.y, z: values.z, t: values.t,
        timestamp: new Date().toISOString(),
      }
      setPrediction(record)
      setHistory(prev => [...prev, record])
    } catch (e) {
      setPrediction({ error: e.message, predicted_temperature: null })
    } finally { setLoading(false) }
  }, [loading, values])

  return (
    <div className="app">
      <Header
        mode={mode}
        onModeChange={setMode}
        backendStatus={backendStatus}
        modelStatus={modelLoaded}
      />
      <main className="app-main" style={{display:'flex', flexDirection:'column', minHeight:0}}>
        <Dashboard
          mode={mode}
          values={values}
          onValuesChange={setValues}
          prediction={prediction}
          loading={loading}
          onPredict={handlePredict}
          history={history}
          onClearHistory={() => setHistory([])}
          onLoadCoords={(coords) => setValues(prev => ({...prev, ...coords}))}
          backendStatus={backendStatus}
          onStatusChange={handleStatusChange}
        />
      </main>
    </div>
  )
}
