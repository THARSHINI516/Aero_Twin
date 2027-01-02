/**
 * TurbineViewer – Premium 3D turbine viewer with heatmap,
 * viewer controls, temperature legend and prediction point marker.
 */
import React, { useEffect, useRef, useState, useMemo, useCallback } from 'react'
import { Canvas, useThree } from '@react-three/fiber'
import { OrbitControls, Grid } from '@react-three/drei'
import * as THREE from 'three'
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js'

// ── Icons (inline SVG) ──────────────────────────────────────────────────────
const I = {
  reset:     <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/></svg>,
  top:       <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><rect x="3" y="3" width="18" height="18" rx="2"/><line x1="12" y1="3" x2="12" y2="21"/><line x1="3" y1="12" x2="21" y2="12"/></svg>,
  front:     <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><rect x="3" y="3" width="18" height="18" rx="2"/><line x1="3" y1="12" x2="21" y2="12"/></svg>,
  side:      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><rect x="3" y="3" width="18" height="18" rx="2"/><line x1="12" y1="3" x2="12" y2="21"/></svg>,
  grid:      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/></svg>,
  axes:      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><line x1="3" y1="21" x2="21" y2="3"/><line x1="3" y1="21" x2="3" y2="3"/><line x1="3" y1="21" x2="21" y2="21"/></svg>,
  wire:      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polygon points="12 2 22 20 2 20"/></svg>,
  rotate:    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M21.5 2v6h-6"/><path d="M2.5 12a10 10 0 0 1 10-10c2.76 0 5.26 1.12 7.07 2.93L21.5 8"/><path d="M2.5 22v-6h6"/><path d="M21.5 12a10 10 0 0 1-10 10c-2.76 0-5.26-1.12-7.07-2.93L2.5 16"/></svg>,
  fullscreen:<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/><line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/></svg>,
  screenshot:<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>,
}

// ── Colour mapping ──────────────────────────────────────────────────────────
function tempToColor(t) {
  t = Math.max(0, Math.min(1, t))
  let r, g, b
  if (t < 0.2)      { const s = t/0.2;    r=0;   g=s*0.5; b=1 }
  else if (t < 0.4) { const s=(t-0.2)/0.2; r=0;  g=0.5+s*0.5; b=1-s }
  else if (t < 0.6) { const s=(t-0.4)/0.2; r=s;  g=1; b=0 }
  else if (t < 0.8) { const s=(t-0.6)/0.2; r=1;  g=1-s*0.5; b=0 }
  else              { const s=(t-0.8)/0.2;  r=1;  g=0.5-s*0.5; b=0 }
  return new THREE.Color(r, g, b)
}

function applyHeatmap(geometry, tempFn) {
  const pos = geometry.attributes.position
  const colors = new Float32Array(pos.count * 3)
  for (let i = 0; i < pos.count; i++) {
    const c = tempToColor(tempFn(pos.getX(i), pos.getY(i), pos.getZ(i)))
    colors[i*3]=c.r; colors[i*3+1]=c.g; colors[i*3+2]=c.b
  }
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3))
}

function getBBox(geometry) {
  geometry.computeBoundingBox()
  const bb = geometry.boundingBox
  return { minX:bb.min.x, maxX:bb.max.x, minY:bb.min.y, maxY:bb.max.y, minZ:bb.min.z, maxZ:bb.max.z }
}

function makeTemperatureFn(mode, bbox) {
  const { minX,maxX,minY,maxY,minZ,maxZ } = bbox
  const rX=maxX-minX||1, rY=maxY-minY||1, rZ=maxZ-minZ||1
  switch (mode) {
    case 'leading_edge': return (x)    => 1-Math.pow((x-minX)/rX, 0.5)
    case 'tip':          return (x,y)  => Math.pow((y-minY)/rY, 1.5)
    case 'pressure_side':return (x,y,z)=> 0.3+0.7*((z-minZ)/rZ)
    case 'gradient':
    default:
      return (x,y) => {
        const tX=(x-minX)/rX, tY=(y-minY)/rY
        return Math.min(1, 0.35 + 0.55*(1-tX) + 0.12*tY)
      }
  }
}

// ── Camera controller ───────────────────────────────────────────────────────
function CameraController({ command, autoRotate, controlsRef }) {
  const { camera, gl } = useThree()
  useEffect(() => {
    if (!command || !controlsRef.current) return
    const ctrl = controlsRef.current
    const anim = (target, pos, dur=600) => {
      const start = { px:camera.position.x, py:camera.position.y, pz:camera.position.z,
                      tx:ctrl.target.x, ty:ctrl.target.y, tz:ctrl.target.z }
      const t0 = performance.now()
      const step = (now) => {
        const p = Math.min((now-t0)/dur, 1)
        const e = 1-Math.pow(1-p,3)
        camera.position.set(
          start.px+(pos[0]-start.px)*e,
          start.py+(pos[1]-start.py)*e,
          start.pz+(pos[2]-start.pz)*e
        )
        ctrl.target.set(
          start.tx+(target[0]-start.tx)*e,
          start.ty+(target[1]-start.ty)*e,
          start.tz+(target[2]-start.tz)*e
        )
        ctrl.update()
        if (p < 1) requestAnimationFrame(step)
      }
      requestAnimationFrame(step)
    }
    if (command==='reset')  anim([0,0,0],[9,5,12])
    if (command==='top')    anim([0,0,0],[0,18,0])
    if (command==='front')  anim([0,0,0],[0,0,18])
    if (command==='side')   anim([0,0,0],[18,0,0])
  }, [command])

  return (
    <OrbitControls
      ref={controlsRef}
      enablePan enableZoom enableRotate
      minDistance={2} maxDistance={50}
      autoRotate={autoRotate}
      autoRotateSpeed={1.2}
    />
  )
}

// ── Axes helper ─────────────────────────────────────────────────────────────
function AxesHelper() {
  return <primitive object={new THREE.AxesHelper(4)} />
}

// ── HPT model ────────────────────────────────────────────────────────────────
function HptModel({ geometry, heatmapMode, wireframe }) {
  const meshRef = useRef()
  const coloredGeom = useMemo(() => {
    if (!geometry) return null
    const g = geometry.clone()
    const bbox = getBBox(g)
    applyHeatmap(g, makeTemperatureFn(heatmapMode, bbox))
    return g
  }, [geometry, heatmapMode])
  useEffect(() => { if (meshRef.current) meshRef.current.rotation.x = -Math.PI/2 }, [])
  if (!coloredGeom) return null
  return (
    <mesh ref={meshRef} geometry={coloredGeom}>
      <meshStandardMaterial vertexColors metalness={0.4} roughness={0.45} wireframe={wireframe} side={THREE.DoubleSide} />
    </mesh>
  )
}

// ── Procedural fallback ──────────────────────────────────────────────────────
function ProceduralBlade({ heatmapMode, wireframe }) {
  const geometry = useMemo(() => {
    const g = new THREE.CylinderGeometry(0.18, 0.28, 2.6, 32, 10, false)
    const pos = g.attributes.position
    for (let i = 0; i < pos.count; i++) {
      const y=pos.getY(i), tw=y*0.35
      const x=pos.getX(i), z=pos.getZ(i)
      pos.setX(i, x*Math.cos(tw)-z*Math.sin(tw))
      pos.setZ(i, x*Math.sin(tw)+z*Math.cos(tw))
    }
    g.computeVertexNormals()
    applyHeatmap(g, makeTemperatureFn(heatmapMode, getBBox(g)))
    return g
  }, [heatmapMode])
  return <mesh geometry={geometry}><meshStandardMaterial vertexColors metalness={0.4} roughness={0.45} wireframe={wireframe} /></mesh>
}

// ── STL loader ───────────────────────────────────────────────────────────────
function ModelLoader({ onLoaded, onFallback }) {
  useEffect(() => {
    const loader = new STLLoader()
    loader.load('/models/hpt.STL',
      (geo) => {
        geo.computeBoundingBox()
        const sz = new THREE.Vector3()
        geo.boundingBox.getSize(sz)
        const scale = 7.0 / Math.max(sz.x, sz.y, sz.z)
        geo.scale(scale, scale, scale)
        geo.center()
        geo.computeVertexNormals()
        onLoaded(geo)
      },
      undefined,
      () => { console.warn('hpt.STL missing; using procedural blade.'); onFallback() }
    )
  }, [])
  return null
}

// ── Prediction point sphere ───────────────────────────────────────────────────
function PredictionPoint({ coords }) {
  if (!coords) return null
  return (
    <mesh position={[coords.x*4-2, coords.y*4-2, coords.z*4-2]}>
      <sphereGeometry args={[0.12, 12, 12]} />
      <meshStandardMaterial color="#00d4ff" emissive="#00d4ff" emissiveIntensity={0.8} />
    </mesh>
  )
}

// ── Main component ────────────────────────────────────────────────────────────
export default function TurbineViewer({ heatmapMode='gradient', predictionCoords=null }) {
  const [stlGeometry, setStlGeometry]   = useState(null)
  const [usingFallback, setFallback]    = useState(false)
  const [showGrid, setShowGrid]         = useState(true)
  const [showAxes, setShowAxes]         = useState(false)
  const [wireframe, setWireframe]       = useState(false)
  const [autoRotate, setAutoRotate]     = useState(false)
  const [cameraCmd, setCameraCmd]       = useState(null)
  const controlsRef                     = useRef()
  const containerRef                    = useRef()

  const triggerCamera = useCallback((cmd) => {
    setCameraCmd(null)
    setTimeout(() => setCameraCmd(cmd), 10)
  }, [])

  const handleFullscreen = () => {
    if (!document.fullscreenElement) containerRef.current?.requestFullscreen()
    else document.exitFullscreen()
  }

  const handleScreenshot = () => {
    const canvas = containerRef.current?.querySelector('canvas')
    if (!canvas) return
    const url = canvas.toDataURL('image/png')
    const a = document.createElement('a')
    a.href = url; a.download = 'aerotwin-viewer.png'; a.click()
  }

  const Btn = ({ cmd, icon, title, active }) => (
    <button
      className={`viewer-btn ${active ? 'active' : ''}`}
      title={title}
      onClick={cmd}
    >
      {icon}
    </button>
  )

  return (
    <div className="viewer-card" ref={containerRef}>
      <div className="card-header">
        <h2 className="card-title">
          <svg className="card-title-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <circle cx="12" cy="12" r="3"/><path d="M12 1v4M12 19v4M4.22 4.22l2.83 2.83M16.95 16.95l2.83 2.83M1 12h4M19 12h4M4.22 19.78l2.83-2.83M16.95 7.05l2.83-2.83"/>
          </svg>
          3D Turbine Viewer · Temperature Heatmap
        </h2>
        <div className="card-actions">
          <span className="badge badge-blue" style={{fontSize:'0.62rem'}}>GE EEE HPT · ~20k triangles</span>
        </div>
      </div>

      <div className="viewer-canvas-wrap" style={{flex:1, minHeight:0, position:'relative'}}>
        <Canvas
          camera={{ position: [9, 5, 12], fov: 40 }}
          gl={{ preserveDrawingBuffer: true }}
          style={{ background: 'transparent' }}
        >
          {/* Background */}
          <color attach="background" args={['#070d1a']} />

          {/* Lighting */}
          <ambientLight intensity={0.35} />
          <directionalLight position={[8, 12, 8]}  intensity={1.2} castShadow />
          <directionalLight position={[-6, -4, -8]} intensity={0.4} color="#4080ff" />
          <directionalLight position={[0,  -8, 4]}  intensity={0.25} color="#80c0ff" />
          <pointLight position={[0, 8, 0]} intensity={0.5} color="#ffffff" />

          {/* Model */}
          <ModelLoader onLoaded={setStlGeometry} onFallback={() => setFallback(true)} />
          {stlGeometry && <HptModel geometry={stlGeometry} heatmapMode={heatmapMode} wireframe={wireframe} />}
          {usingFallback && <ProceduralBlade heatmapMode={heatmapMode} wireframe={wireframe} />}

          {/* Prediction point */}
          <PredictionPoint coords={predictionCoords} />

          {/* Grid */}
          {showGrid && (
            <Grid args={[40,40]} cellColor="#1a2a42" sectionColor="#243a5a" fadeDistance={50} infiniteGrid />
          )}

          {/* Axes */}
          {showAxes && <AxesHelper />}

          {/* Camera */}
          <CameraController command={cameraCmd} autoRotate={autoRotate} controlsRef={controlsRef} />
        </Canvas>

        {/* Viewer controls - left side */}
        <div className="viewer-controls">
          <div className="viewer-btn-group">
            <Btn cmd={() => triggerCamera('reset')}  icon={I.reset}  title="Reset camera" />
            <Btn cmd={() => triggerCamera('top')}    icon={I.top}    title="Top view" />
            <Btn cmd={() => triggerCamera('front')}  icon={I.front}  title="Front view" />
            <Btn cmd={() => triggerCamera('side')}   icon={I.side}   title="Side view" />
          </div>
          <div className="viewer-btn-group" style={{marginTop:4}}>
            <Btn cmd={() => setShowGrid(v=>!v)}    icon={I.grid}       title="Toggle grid"      active={showGrid} />
            <Btn cmd={() => setShowAxes(v=>!v)}    icon={I.axes}       title="Toggle axes"      active={showAxes} />
            <Btn cmd={() => setWireframe(v=>!v)}   icon={I.wire}       title="Wireframe mode"   active={wireframe} />
            <Btn cmd={() => setAutoRotate(v=>!v)}  icon={I.rotate}     title="Auto rotate"      active={autoRotate} />
            <Btn cmd={handleFullscreen}            icon={I.fullscreen} title="Fullscreen" />
            <Btn cmd={handleScreenshot}            icon={I.screenshot} title="Save screenshot" />
          </div>
        </div>

        {/* Temperature legend - top right */}
        <div className="temp-legend">
          <div className="temp-legend-title">Wall Temperature</div>
          <div className="temp-legend-bar" />
          <div className="temp-legend-labels"><span>850 K</span><span>1150 K</span><span>1450 K</span></div>
          <div className="temp-legend-note">Demo pattern · synthetic</div>
        </div>

        {/* Prediction point info */}
        {predictionCoords && (
          <div className="point-marker-info">
            ● Prediction point ({predictionCoords.x.toFixed(2)}, {predictionCoords.y.toFixed(2)}, {predictionCoords.z.toFixed(2)})
          </div>
        )}

        {/* Hint */}
        <div className="viewer-hint">
          {stlGeometry
            ? 'drag · scroll · right-drag  |  GE EEE HPT geometry'
            : usingFallback ? 'Procedural blade (STL not loaded)'
            : 'Loading geometry…'}
        </div>
      </div>
    </div>
  )
}
