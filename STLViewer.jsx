/**
 * STLViewer — pure HTML5 Canvas 3D STL renderer with temperature heatmap.
 *
 * Supports two modes:
 *   1. Solid colour mode (colour prop)      — engineering material look
 *   2. Heatmap mode (heatmapData prop)      — per-triangle temperature gradient
 *
 * Heatmap colour scale: blue (cool) → cyan → lime → yellow → red (hot)
 * Maps Twall_K linearly from tmin→tmax onto this 5-stop gradient.
 *
 * No Three.js or any 3D library. Pure HTML5 Canvas.
 */

import { useEffect, useRef, useState, useCallback } from 'react'

// ── Binary STL parser ─────────────────────────────────────────────────────────
function parseBinarySTL(buffer) {
  const view  = new DataView(buffer)
  const nTri  = view.getUint32(80, true)
  const tris  = []
  let off = 84
  for (let i = 0; i < nTri; i++) {
    const n = [view.getFloat32(off, true), view.getFloat32(off+4, true), view.getFloat32(off+8, true)]
    const v = []
    for (let j = 0; j < 3; j++) {
      v.push([
        view.getFloat32(off + 12 + j*12,     true),
        view.getFloat32(off + 12 + j*12 + 4, true),
        view.getFloat32(off + 12 + j*12 + 8, true),
      ])
    }
    tris.push({ n, v })
    off += 50
  }
  return tris
}

// ── Centre and scale to [-1, 1] ───────────────────────────────────────────────
function normaliseGeometry(tris) {
  let xMn=Infinity,xMx=-Infinity,yMn=Infinity,yMx=-Infinity,zMn=Infinity,zMx=-Infinity
  for (const t of tris) for (const [x,y,z] of t.v) {
    if(x<xMn)xMn=x; if(x>xMx)xMx=x
    if(y<yMn)yMn=y; if(y>yMx)yMx=y
    if(z<zMn)zMn=z; if(z>zMx)zMx=z
  }
  const cx=(xMn+xMx)/2, cy=(yMn+yMx)/2, cz=(zMn+zMx)/2
  const sc = 2 / (Math.max(xMx-xMn, yMx-yMn, zMx-zMn) || 1)
  return tris.map(t => ({
    n: t.n,
    v: t.v.map(([x,y,z]) => [(x-cx)*sc, (y-cy)*sc, (z-cz)*sc]),
  }))
}

// ── 3D math ───────────────────────────────────────────────────────────────────
const rotX = ([x,y,z],a) => [x, y*Math.cos(a)-z*Math.sin(a), y*Math.sin(a)+z*Math.cos(a)]
const rotY = ([x,y,z],a) => [x*Math.cos(a)+z*Math.sin(a), y, -x*Math.sin(a)+z*Math.cos(a)]
const proj = ([x,y,z],fov,cx,cy) => { const d=fov/(fov+z+3); return [cx+x*d*fov, cy-y*d*fov] }
const dot  = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2]

// ── Temperature → RGB colour scale ───────────────────────────────────────────
// 5-stop gradient: blue → cyan → lime → yellow → red
const STOPS = [
  [0.00, [30,  58, 138]],   // deep blue   (coldest)
  [0.25, [14, 165, 233]],   // sky blue
  [0.50, [52, 211, 153]],   // emerald
  [0.75, [251, 191,  36]],  // amber
  [1.00, [239,  68,  68]],  // red         (hottest)
]

function tempToRGB(t, tmin, tmax) {
  const frac = tmax > tmin ? Math.max(0, Math.min(1, (t - tmin) / (tmax - tmin))) : 0.5
  for (let i = 0; i < STOPS.length - 1; i++) {
    const [s0, c0] = STOPS[i]
    const [s1, c1] = STOPS[i + 1]
    if (frac <= s1) {
      const k = (frac - s0) / (s1 - s0)
      return [
        Math.round(c0[0] + k * (c1[0] - c0[0])),
        Math.round(c0[1] + k * (c1[1] - c0[1])),
        Math.round(c0[2] + k * (c1[2] - c0[2])),
      ]
    }
  }
  return STOPS[STOPS.length - 1][1]
}

// ── Main component ────────────────────────────────────────────────────────────
/**
 * @param {{
 *   url: string,
 *   colour?: string,
 *   label?: string,
 *   visible?: boolean,
 *   height?: number,
 *   className?: string,
 *   heatmapData?: { twall: Float32Array, tmin: number, tmax: number } | null,
 * }} props
 */
export default function STLViewer({
  url,
  colour      = '#38bdf8',
  label       = '',
  visible     = true,
  height      = 480,
  className   = '',
  heatmapData = null,   // ← per-triangle temperature data
}) {
  const canvasRef = useRef(null)
  const stateRef  = useRef({ rotX:0.3, rotY:-0.5, zoom:220, dragging:false, lastX:0, lastY:0, panX:0, panY:0 })
  const triRef    = useRef(null)
  const rafRef    = useRef(null)
  const [status, setStatus] = useState('loading')

  // ── Load STL ──────────────────────────────────────────────────────────────
  useEffect(() => {
    setStatus('loading')
    fetch(url)
      .then(r => { if (!r.ok) throw new Error(r.status); return r.arrayBuffer() })
      .then(buf => { triRef.current = normaliseGeometry(parseBinarySTL(buf)); setStatus('ready') })
      .catch(() => setStatus('error'))
  }, [url])

  // ── Render loop ───────────────────────────────────────────────────────────
  const draw = useCallback(() => {
    const canvas = canvasRef.current
    const tris   = triRef.current
    if (!canvas || !tris || !visible) return
    const ctx = canvas.getContext('2d')
    const W = canvas.width, H = canvas.height
    const { rotX: rx, rotY: ry, zoom, panX, panY } = stateRef.current
    const cx = W/2 + panX, cy = H/2 + panY
    const lNorm = (() => { const l=[0.6,0.8,0.5], len=Math.sqrt(dot(l,l)); return l.map(v=>v/len) })()

    ctx.clearRect(0,0,W,H)
    ctx.fillStyle='#0a0f1e'; ctx.fillRect(0,0,W,H)

    // Parse base colour for solid mode
    const br = parseInt(colour.slice(1,3),16)
    const bg = parseInt(colour.slice(3,5),16)
    const bb = parseInt(colour.slice(5,7),16)

    const hm   = heatmapData
    const tmin = hm?.tmin ?? 0
    const tmax = hm?.tmax ?? 1

    // Transform + sort
    const rendered = tris.map((t, i) => {
      const rv = t.v.map(v => rotY(rotX(v, rx), ry))
      const depth = (rv[0][2]+rv[1][2]+rv[2][2])/3
      const rn = rotY(rotX(t.n, rx), ry)
      const brightness = Math.max(0.18, Math.min(1, dot(rn, lNorm)))
      const pr = rv.map(v => proj(v, zoom, cx, cy))
      return { pr, depth, brightness, triIdx: i }
    })
    rendered.sort((a,b) => a.depth - b.depth)

    // Draw
    for (const { pr, brightness, triIdx } of rendered) {
      let fr, fg, fb
      if (hm?.twall && triIdx < hm.twall.length) {
        // Heatmap mode — temperature colour
        const t = hm.twall[triIdx]
        const [hr, hg, hb] = tempToRGB(t, tmin, tmax)
        fr = Math.round(hr * brightness)
        fg = Math.round(hg * brightness)
        fb = Math.round(hb * brightness)
      } else {
        // Solid colour mode
        fr = Math.round(br * brightness)
        fg = Math.round(bg * brightness)
        fb = Math.round(bb * brightness)
      }
      ctx.beginPath()
      ctx.moveTo(pr[0][0], pr[0][1])
      ctx.lineTo(pr[1][0], pr[1][1])
      ctx.lineTo(pr[2][0], pr[2][1])
      ctx.closePath()
      ctx.fillStyle = `rgb(${fr},${fg},${fb})`
      ctx.fill()
    }

    // Label
    if (label) {
      ctx.fillStyle='rgba(0,0,0,0.55)'; ctx.fillRect(8,8,label.length*8+12,24)
      ctx.fillStyle = hm ? '#fbbf24' : colour
      ctx.font='13px Inter,sans-serif'; ctx.fillText(label, 14, 25)
      if (hm) {
        const range = `${tmin.toFixed(0)}–${tmax.toFixed(0)} K`
        ctx.fillStyle='rgba(0,0,0,0.5)'; ctx.fillRect(W-range.length*8-16, 8, range.length*8+12, 24)
        ctx.fillStyle='#fde68a'; ctx.fillText(range, W-range.length*8-10, 25)
      }
    }
  }, [colour, label, visible, heatmapData])

  useEffect(() => {
    if (status !== 'ready') return
    const loop = () => { draw(); rafRef.current = requestAnimationFrame(loop) }
    rafRef.current = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(rafRef.current)
  }, [status, draw])

  // ── Mouse controls ────────────────────────────────────────────────────────
  const onMouseDown = e => { stateRef.current.dragging=true; stateRef.current.lastX=e.clientX; stateRef.current.lastY=e.clientY }
  const onMouseUp   = ()  => { stateRef.current.dragging=false }
  const onMouseMove = e => {
    if (!stateRef.current.dragging) return
    const dx=e.clientX-stateRef.current.lastX, dy=e.clientY-stateRef.current.lastY
    if (e.buttons===1) { stateRef.current.rotY+=dx*0.01; stateRef.current.rotX+=dy*0.01 }
    else if (e.buttons===2) { stateRef.current.panX+=dx; stateRef.current.panY+=dy }
    stateRef.current.lastX=e.clientX; stateRef.current.lastY=e.clientY
  }
  const onWheel = e => { e.preventDefault(); stateRef.current.zoom=Math.max(80,Math.min(800,stateRef.current.zoom-e.deltaY*0.5)) }
  const tRef = useRef(null)
  const onTouchStart = e => { tRef.current={x:e.touches[0].clientX,y:e.touches[0].clientY} }
  const onTouchMove  = e => {
    if (!tRef.current) return
    const dx=e.touches[0].clientX-tRef.current.x, dy=e.touches[0].clientY-tRef.current.y
    stateRef.current.rotY+=dx*0.012; stateRef.current.rotX+=dy*0.012
    tRef.current={x:e.touches[0].clientX,y:e.touches[0].clientY}
  }

  if (!visible) return null

  return (
    <div className={`relative rounded-xl overflow-hidden ${className}`}
         style={{ height, background:'#0a0f1e' }}>
      {status==='loading' && (
        <div style={{position:'absolute',inset:0,display:'flex',alignItems:'center',justifyContent:'center',color:'#94a3b8',fontSize:13}}>
          Loading {label}…
        </div>
      )}
      {status==='error' && (
        <div style={{position:'absolute',inset:0,display:'flex',alignItems:'center',justifyContent:'center',color:'#f87171',fontSize:13}}>
          Failed to load {label}
        </div>
      )}
      <canvas
        ref={canvasRef}
        width={800}
        height={height}
        style={{width:'100%',height:'100%',cursor:'grab',display:status==='ready'?'block':'none'}}
        onMouseDown={onMouseDown} onMouseUp={onMouseUp} onMouseLeave={onMouseUp}
        onMouseMove={onMouseMove} onWheel={onWheel} onContextMenu={e=>e.preventDefault()}
        onTouchStart={onTouchStart} onTouchMove={onTouchMove}
      />
    </div>
  )
}
