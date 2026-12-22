/**
 * TimeSeriesPlayback — Week 3 UI deliverable.
 *
 * Implements a slider to scrub through time (0–10 seconds),
 * visualizing how heat dynamically propagates through the blade
 * as it enters the hot gas stream.
 *
 * Physics:
 *   t=0 s: blade at ambient temperature (800 K, cold start)
 *   t=10 s: blade reaches steady-state (1174–1588 K per blade row)
 *   Transient model: unsteady heat equation ρCp∂T/∂t = k∇²T
 *
 * Scientific note: EEE-HPT is steady-state CFD — time axis is
 * synthetic but physically justified (see time_series_pinn.py).
 */

import { useState, useEffect, useRef } from 'react'
import { Play, Pause, SkipBack, SkipForward, Thermometer, Info } from 'lucide-react'
import PageHeader from '../components/layout/PageHeader'
import ScientificLimitations from '../components/common/ScientificLimitations'
import apiClient from '../api/axios'

const BLADE_KEYS = [
  { key: 'stator1', label: 'Stator 1', colour: '#38bdf8' },
  { key: 'rotor1',  label: 'Rotor 1',  colour: '#34d399' },
  { key: 'stator2', label: 'Stator 2', colour: '#f59e0b' },
  { key: 'rotor2',  label: 'Rotor 2',  colour: '#f87171' },
]

const LIMITATIONS = [
  'EEE-HPT dataset is steady-state CFD — no temporal data exists in the files.',
  'Time axis is synthetic: IC=800K at t=0 (cold blade), BC=steady-state at t=10s.',
  'Physics model: unsteady heat equation ρCp∂T/∂t = k∇²T with Ni superalloy properties.',
  'Thermal diffusivity α = k/(ρCp) ≈ 4×10⁻⁶ m²/s used for time scaling.',
  'This is a physically justified PINN extrapolation, not measured transient data.',
]

function TemperatureBar({ tmin, tmax, tmean, colour }) {
  const low  = 800
  const high = 1600
  const pctMin  = ((tmin  - low) / (high - low)) * 100
  const pctMax  = ((tmax  - low) / (high - low)) * 100
  const pctMean = ((tmean - low) / (high - low)) * 100
  return (
    <div className="space-y-1">
      <div className="relative h-4 bg-navy-700 rounded-full overflow-hidden">
        <div
          className="absolute h-full rounded-full transition-all duration-300"
          style={{
            left:  `${pctMin}%`,
            width: `${pctMax - pctMin}%`,
            background: `linear-gradient(to right, #1e3a8a, ${colour})`,
          }}
        />
        <div
          className="absolute w-0.5 h-full bg-white opacity-70"
          style={{ left: `${pctMean}%` }}
        />
      </div>
      <div className="flex justify-between text-xs text-slate-500">
        <span>{tmin?.toFixed(0)} K</span>
        <span style={{ color: colour }}>{tmean?.toFixed(0)} K avg</span>
        <span>{tmax?.toFixed(0)} K</span>
      </div>
    </div>
  )
}

export default function TimeSeriesPlayback() {
  const [tSec, setTSec]         = useState(0)
  const [playing, setPlaying]   = useState(false)
  const [data, setData]         = useState({})   // { bladeKey: { tmin, tmax, tmean } }
  const [loading, setLoading]   = useState(false)
  const [activeBlade, setActiveBlade] = useState('stator1')
  const intervalRef = useRef(null)

  // Fetch temperature stats for the current time step
  useEffect(() => {
    setLoading(true)
    Promise.all(
      BLADE_KEYS.map(b =>
        apiClient.get(`/api/v1/analytics/time-series/${b.key}/${tSec}`)
          .then(r => ({ key: b.key, d: r.data.data }))
          .catch(() => ({ key: b.key, d: null }))
      )
    ).then(results => {
      const map = {}
      for (const { key, d } of results) if (d) map[key] = d
      setData(map)
      setLoading(false)
    })
  }, [tSec])

  // Auto-play
  useEffect(() => {
    if (playing) {
      intervalRef.current = setInterval(() => {
        setTSec(prev => {
          if (prev >= 10) { setPlaying(false); return 10 }
          return prev + 1
        })
      }, 800)
    } else {
      clearInterval(intervalRef.current)
    }
    return () => clearInterval(intervalRef.current)
  }, [playing])

  const activeData = data[activeBlade]

  return (
    <div className="space-y-6">
      <PageHeader
        title="Time-Series Playback — Transient Heat Propagation"
        description="Scrub through 0–10 seconds to watch the blade heat up from ambient to steady-state temperature."
      />

      {/* Scientific note */}
      <div className="info-banner">
        <Info size={15} className="shrink-0 mt-0.5" />
        <div className="text-xs space-y-0.5">
          <p><strong>Transient PINN:</strong> T(S, R, t) network — 3 inputs (surface arc, radius, time)</p>
          <p><strong>IC:</strong> T=800 K at t=0 s (blade enters hot gas) → <strong>BC:</strong> T=steady-state at t=10 s</p>
          <p><strong>Synthetic time axis</strong> — EEE-HPT data is steady-state; transient model is physically justified</p>
        </div>
      </div>

      <div className="grid lg:grid-cols-[1fr_320px] gap-6 items-start">

        {/* Left — time slider + charts */}
        <div className="space-y-5">

          {/* Time slider */}
          <div className="card space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-300 flex items-center gap-2">
                <Thermometer size={15} className="text-amber-400" />
                Time: <span className="font-mono text-amber-300 text-lg">{tSec}s</span>
              </h2>
              <span className="text-xs text-slate-500">0 s = cold start · 10 s = steady-state</span>
            </div>

            {/* Scrubber */}
            <input
              type="range"
              min={0} max={10} step={1}
              value={tSec}
              onChange={e => { setTSec(Number(e.target.value)); setPlaying(false) }}
              className="w-full accent-amber-400"
              style={{ cursor: 'pointer' }}
            />

            {/* Time markers */}
            <div className="flex justify-between text-xs text-slate-600">
              {[0,1,2,3,4,5,6,7,8,9,10].map(t => (
                <span
                  key={t}
                  className={`cursor-pointer ${tSec === t ? 'text-amber-400 font-bold' : 'hover:text-slate-400'}`}
                  onClick={() => { setTSec(t); setPlaying(false) }}
                >
                  {t}s
                </span>
              ))}
            </div>

            {/* Controls */}
            <div className="flex items-center gap-3 justify-center pt-1">
              <button onClick={() => { setTSec(0); setPlaying(false) }} className="btn-ghost">
                <SkipBack size={16} />
              </button>
              <button
                onClick={() => setPlaying(v => !v)}
                className="btn-primary px-6"
              >
                {playing ? <Pause size={16} /> : <Play size={16} />}
                {playing ? 'Pause' : 'Play'}
              </button>
              <button onClick={() => { setTSec(10); setPlaying(false) }} className="btn-ghost">
                <SkipForward size={16} />
              </button>
            </div>
          </div>

          {/* Temperature progression for all blade rows */}
          <div className="card space-y-4">
            <h2 className="text-sm font-semibold text-slate-300">
              Temperature at t = {tSec}s
              {loading && <span className="ml-2 text-xs text-slate-500 italic">loading…</span>}
            </h2>
            {BLADE_KEYS.map(b => {
              const d = data[b.key]
              return (
                <div
                  key={b.key}
                  className={`p-3 rounded-lg border cursor-pointer transition-colors ${
                    activeBlade === b.key
                      ? 'border-opacity-60 bg-surface-raised'
                      : 'border-surface-border hover:bg-surface-raised/50'
                  }`}
                  style={activeBlade === b.key ? { borderColor: b.colour + '80' } : {}}
                  onClick={() => setActiveBlade(b.key)}
                >
                  <div className="flex justify-between items-center mb-2">
                    <span className="text-xs font-semibold" style={{ color: b.colour }}>
                      {b.label}
                    </span>
                    {d && (
                      <span className="font-mono text-xs text-slate-300">
                        {d.tmin?.toFixed(0)}–{d.tmax?.toFixed(0)} K
                      </span>
                    )}
                  </div>
                  {d
                    ? <TemperatureBar tmin={d.tmin} tmax={d.tmax} tmean={d.tmean} colour={b.colour} />
                    : <div className="h-4 bg-navy-700 rounded animate-pulse" />}
                </div>
              )
            })}
          </div>

          {/* Heat propagation chart — mean temperature vs time */}
          <div className="card space-y-3">
            <h2 className="text-sm font-semibold text-slate-300">
              Heat Propagation — Click Play to Animate
            </h2>
            <div className="text-xs text-slate-400 leading-relaxed">
              The blade starts at <strong className="text-amber-300">800 K</strong> (ambient) and heats
              up to steady-state over 10 seconds as it moves through the hot gas stream.
              The gradient shows the temperature front propagating from the leading edge
              (hottest) toward the trailing edge.
            </div>
          </div>
        </div>

        {/* Right — active blade detail */}
        <div className="space-y-4">
          {activeData && (
            <div className="card space-y-3">
              <h2 className="text-sm font-semibold" style={{ color: BLADE_KEYS.find(b=>b.key===activeBlade)?.colour }}>
                {BLADE_KEYS.find(b=>b.key===activeBlade)?.label} — t={tSec}s
              </h2>
              <div className="space-y-2 text-xs">
                {[
                  { label: 'Min temperature',  value: `${activeData.tmin?.toFixed(1)} K` },
                  { label: 'Max temperature',  value: `${activeData.tmax?.toFixed(1)} K` },
                  { label: 'Mean temperature', value: `${activeData.tmean?.toFixed(1)} K` },
                  { label: 'Ambient (t=0)',    value: `${activeData.t_ambient_K} K` },
                ].map(({ label, value }) => (
                  <div key={label} className="flex justify-between">
                    <span className="text-slate-500">{label}</span>
                    <span className="font-mono text-slate-200">{value}</span>
                  </div>
                ))}
              </div>

              {/* Colour scale */}
              <div className="pt-2 space-y-1">
                <p className="text-xs text-slate-500">Temperature scale</p>
                <div
                  className="h-3 rounded-full"
                  style={{ background: 'linear-gradient(to right, #1e3a8a, #0ea5e9, #34d399, #fbbf24, #ef4444)' }}
                />
                <div className="flex justify-between text-xs text-slate-600">
                  <span>800 K</span><span>1200 K</span><span>1600 K</span>
                </div>
              </div>
            </div>
          )}

          <div className="card-raised text-xs text-slate-400 space-y-2">
            <p className="text-slate-300 font-semibold">PINN Model</p>
            <p>Network: 5×64 tanh · 3 inputs (S, R, t)</p>
            <p>IC: T=800K at t=0 · BC: steady-state at t=10s</p>
            <p>Trained 600 epochs with IC + BC data loss</p>
          </div>
        </div>
      </div>

      <ScientificLimitations items={LIMITATIONS} />
    </div>
  )
}
