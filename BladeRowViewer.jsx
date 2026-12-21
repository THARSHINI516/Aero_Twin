/**
 * BladeRowViewer — shows all four blade meshes with optional temperature heatmap.
 * Fetches per-triangle Twall data from /api/v1/analytics/heatmap/{blade_key}
 * and passes it into STLViewer for per-triangle colour rendering.
 */

import { useState, useEffect } from 'react'
import STLViewer from './STLViewer'
import { fetchBladeHeatmap } from '../../api/bladeHeatApi'

const BLADES = [
  { key: 'stator1', url: '/meshes/stator1.stl', label: 'Stator 1', colour: '#38bdf8' },
  { key: 'rotor1',  url: '/meshes/rotor1.stl',  label: 'Rotor 1',  colour: '#34d399' },
  { key: 'stator2', url: '/meshes/stator2.stl', label: 'Stator 2', colour: '#f59e0b' },
  { key: 'rotor2',  url: '/meshes/rotor2.stl',  label: 'Rotor 2',  colour: '#f87171' },
]

/**
 * @param {{
 *   visibility: object,
 *   showHeatmap: boolean,
 *   className: string,
 * }} props
 */
export default function BladeRowViewer({
  visibility  = { stator1: true, rotor1: true, stator2: true, rotor2: true },
  showHeatmap = false,
  className   = '',
}) {
  // Fetch heatmap data for all blades when showHeatmap is true
  const [heatmaps, setHeatmaps] = useState({})
  const [hmLoading, setHmLoading] = useState(false)

  useEffect(() => {
    if (!showHeatmap) return
    setHmLoading(true)
    Promise.all(
      BLADES.map(b =>
        fetchBladeHeatmap(b.key).then(d => ({ key: b.key, data: d }))
      )
    ).then(results => {
      const map = {}
      for (const { key, data } of results) map[key] = data
      setHeatmaps(map)
      setHmLoading(false)
    })
  }, [showHeatmap])

  const visible = BLADES.filter(b => visibility[b.key] !== false)

  if (visible.length === 0) {
    return (
      <div style={{ background:'#0a0f1e', height:480, borderRadius:12,
                    display:'flex', alignItems:'center', justifyContent:'center',
                    color:'#64748b', fontSize:13 }}>
        All blade rows hidden — toggle visibility to show.
      </div>
    )
  }

  if (showHeatmap && hmLoading) {
    return (
      <div style={{ background:'#0a0f1e', height:480, borderRadius:12,
                    display:'flex', alignItems:'center', justifyContent:'center',
                    color:'#fbbf24', fontSize:13 }}>
        Computing temperature heatmap…
      </div>
    )
  }

  const h       = visible.length === 1 ? 480 : 240
  const cols    = visible.length >= 2 ? '1fr 1fr' : '1fr'

  return (
    <div
      style={{
        display: 'grid',
        gridTemplateColumns: visible.length === 1 ? '1fr' : cols,
        gap: 8,
        background: '#0a0f1e',
        borderRadius: 12,
        overflow: 'hidden',
      }}
      className={className}
    >
      {visible.map(b => (
        <STLViewer
          key={b.key}
          url={b.url}
          colour={b.colour}
          label={b.label}
          height={h}
          visible
          heatmapData={showHeatmap ? (heatmaps[b.key] ?? null) : null}
        />
      ))}
    </div>
  )
}
