import React, { useEffect, useRef, useState, useMemo } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { OrbitControls, Grid, Environment, Html } from '@react-three/drei'
import * as THREE from 'three'
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js'

/**
 * TurbineViewer – 3D turbine visualization with temperature heatmap.
 *
 * Mid-Review features:
 *  - Loads real GE EEE HPT geometry (hpt.STL, ~20k triangles)
 *  - Maps predicted/sample temperature scalar to a smooth colour
 *    gradient (heatmap) on every vertex of the mesh
 *  - Colour scale: Blue (cool) → Cyan → Green → Yellow → Red (hot)
 *  - Temperature legend overlay
 *  - Rotate (drag), zoom (scroll), pan (right-drag)
 *  - Procedural blade fallback if STL missing
 */

// ---------------------------------------------------------------------------
// Colour mapping: temperature [0,1] → RGB  (blue→cyan→green→yellow→red)
// ---------------------------------------------------------------------------
function tempToColor(t) {
  // Clamp
  t = Math.max(0, Math.min(1, t))
  let r, g, b
  if (t < 0.25) {
    // Blue → Cyan
    const s = t / 0.25
    r = 0; g = s; b = 1
  } else if (t < 0.5) {
    // Cyan → Green
    const s = (t - 0.25) / 0.25
    r = 0; g = 1; b = 1 - s
  } else if (t < 0.75) {
    // Green → Yellow
    const s = (t - 0.5) / 0.25
    r = s; g = 1; b = 0
  } else {
    // Yellow → Red
    const s = (t - 0.75) / 0.25
    r = 1; g = 1 - s; b = 0
  }
  return new THREE.Color(r, g, b)
}

// ---------------------------------------------------------------------------
// Apply a vertex-colour heatmap to a BufferGeometry based on a
// temperature function f(x, y, z) → [0, 1]
// ---------------------------------------------------------------------------
function applyHeatmap(geometry, tempFn) {
  const pos = geometry.attributes.position
  const count = pos.count
  const colors = new Float32Array(count * 3)
  for (let i = 0; i < count; i++) {
    const x = pos.getX(i)
    const y = pos.getY(i)
    const z = pos.getZ(i)
    const t = tempFn(x, y, z)
    const c = tempToColor(t)
    colors[i * 3]     = c.r
    colors[i * 3 + 1] = c.g
    colors[i * 3 + 2] = c.b
  }
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3))
}

// ---------------------------------------------------------------------------
// Temperature function selector
// ---------------------------------------------------------------------------
function makeTemperatureFn(mode, bbox) {
  /**
   * Returns a function (x,y,z) → [0,1] representing normalised temperature.
   * In production this would fetch from the backend API.
   * For the mid-review demo it uses physically-motivated patterns.
   */
  const { minX, maxX, minY, maxY, minZ, maxZ } = bbox
  const rangeX = maxX - minX || 1
  const rangeY = maxY - minY || 1
  const rangeZ = maxZ - minZ || 1

  switch (mode) {
    case 'leading_edge':
      // Higher temperature near leading edge (small x)
      return (x) => 1 - Math.pow((x - minX) / rangeX, 0.5)
    case 'tip':
      // Higher at blade tip (high y)
      return (x, y) => Math.pow((y - minY) / rangeY, 1.5)
    case 'pressure_side':
      // Gradient from suction to pressure side
      return (x, y, z) => 0.3 + 0.7 * ((z - minZ) / rangeZ)
    case 'uniform':
      return () => 0.75
    case 'gradient':
    default:
      // Combined axial + spanwise gradient (most realistic demo)
      return (x, y, z) => {
        const tX = (x - minX) / rangeX          // 0 at LE, 1 at TE
        const tY = (y - minY) / rangeY          // 0 at hub, 1 at tip
        const base = 0.4 + 0.5 * (1 - tX)      // hotter at LE
        const tip  = 0.15 * tY                  // slight tip heating
        return Math.min(1, base + tip)
      }
  }
}

// ---------------------------------------------------------------------------
// Bounding box helper
// ---------------------------------------------------------------------------
function getBBox(geometry) {
  geometry.computeBoundingBox()
  const bb = geometry.boundingBox
  return {
    minX: bb.min.x, maxX: bb.max.x,
    minY: bb.min.y, maxY: bb.max.y,
    minZ: bb.min.z, maxZ: bb.max.z,
    minT: 850, maxT: 1450,  // representative HPT wall temperature range [K]
  }
}

// ---------------------------------------------------------------------------
// HPT model with heatmap
// ---------------------------------------------------------------------------
function HptModel({ geometry, heatmapMode, onBBoxReady }) {
  const meshRef = useRef()
  const coloredGeom = useMemo(() => {
    if (!geometry) return null
    const g = geometry.clone()
    const bbox = getBBox(g)
    if (onBBoxReady) onBBoxReady(bbox)
    const fn = makeTemperatureFn(heatmapMode, bbox)
    applyHeatmap(g, fn)
    return g
  }, [geometry, heatmapMode])

  useEffect(() => {
    if (meshRef.current) meshRef.current.rotation.x = -Math.PI / 2
  }, [])

  if (!coloredGeom) return null
  return (
    <mesh ref={meshRef} geometry={coloredGeom}>
      <meshStandardMaterial
        vertexColors
        metalness={0.3}
        roughness={0.6}
        side={THREE.DoubleSide}
      />
    </mesh>
  )
}

// ---------------------------------------------------------------------------
// Procedural fallback blade with heatmap
// ---------------------------------------------------------------------------
function ProceduralBlade({ heatmapMode }) {
  const geometry = useMemo(() => {
    const blade = new THREE.CylinderGeometry(0.18, 0.28, 2.4, 32, 8, false)
    const pos = blade.attributes.position
    for (let i = 0; i < pos.count; i++) {
      const y = pos.getY(i)
      const twist = y * 0.35
      const x = pos.getX(i), z = pos.getZ(i)
      pos.setX(i, x * Math.cos(twist) - z * Math.sin(twist))
      pos.setZ(i, x * Math.sin(twist) + z * Math.cos(twist))
    }
    blade.computeVertexNormals()
    const bbox = getBBox(blade)
    const fn = makeTemperatureFn(heatmapMode, bbox)
    applyHeatmap(blade, fn)
    return blade
  }, [heatmapMode])

  return (
    <mesh geometry={geometry}>
      <meshStandardMaterial vertexColors metalness={0.3} roughness={0.6} />
    </mesh>
  )
}

// ---------------------------------------------------------------------------
// STL loader component
// ---------------------------------------------------------------------------
function ModelLoader({ onLoaded, onFallback }) {
  useEffect(() => {
    const loader = new STLLoader()
    loader.load(
      '/models/hpt.STL',
      (geometry) => {
        geometry.computeBoundingBox()
        const size = new THREE.Vector3()
        geometry.boundingBox.getSize(size)
        const scale = 6.0 / Math.max(size.x, size.y, size.z)
        geometry.scale(scale, scale, scale)
        geometry.center()
        geometry.computeVertexNormals()
        onLoaded(geometry)
      },
      undefined,
      () => { console.warn('hpt.STL missing; using procedural blade.'); onFallback() }
    )
  }, [])
  return null
}

// ---------------------------------------------------------------------------
// Colour legend component (HTML overlay)
// ---------------------------------------------------------------------------
function ColorLegend({ minT, maxT }) {
  const stops = [
    { t: 1.0, label: `${maxT} K`, color: '#ff2200' },
    { t: 0.75, label: `${Math.round(minT + 0.75 * (maxT - minT))} K`, color: '#ffcc00' },
    { t: 0.5,  label: `${Math.round(minT + 0.5  * (maxT - minT))} K`, color: '#00cc00' },
    { t: 0.25, label: `${Math.round(minT + 0.25 * (maxT - minT))} K`, color: '#00ccff' },
    { t: 0.0,  label: `${minT} K`, color: '#0033ff' },
  ]
  return (
    <div style={{
      position: 'absolute', top: 12, right: 12,
      background: 'rgba(11,18,32,0.88)', border: '1px solid #22304a',
      borderRadius: 8, padding: '10px 14px', fontSize: '0.76rem',
      color: '#e6ecf5', pointerEvents: 'none', minWidth: 130,
    }}>
      <div style={{ marginBottom: 6, fontWeight: 600, letterSpacing: '0.06em',
                    textTransform: 'uppercase', fontSize: '0.7rem', color: '#8fa3bf' }}>
        Wall Temperature
      </div>
      {stops.map(s => (
        <div key={s.t} style={{ display: 'flex', alignItems: 'center', gap: 7, marginBottom: 3 }}>
          <div style={{ width: 14, height: 14, borderRadius: 2,
                        background: s.color, flexShrink: 0 }} />
          <span>{s.label}</span>
        </div>
      ))}
      <div style={{ marginTop: 7, fontSize: '0.65rem', color: '#8fa3bf' }}>
        Demo pattern — backend not yet connected
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Main exported component
// ---------------------------------------------------------------------------
export default function TurbineViewer({ heatmapMode = 'gradient' }) {
  const [stlGeometry, setStlGeometry] = useState(null)
  const [usingFallback, setUsingFallback] = useState(false)
  const [bbox, setBBox] = useState({ minT: 850, maxT: 1450 })

  return (
    <div className="viewer-card" style={{ flex: 1, position: 'relative' }}>
      <h2 className="card-title">Turbine Blade — Temperature Heatmap</h2>
      <div style={{ flex: 1, minHeight: 0 }}>
        <Canvas camera={{ position: [8, 6, 10], fov: 45 }}>
          <color attach="background" args={['#0b1220']} />
          <ambientLight intensity={0.5} />
          <directionalLight position={[6, 10, 8]} intensity={1.0} />
          <directionalLight position={[-8, -4, -6]} intensity={0.3} />

          <ModelLoader
            onLoaded={setStlGeometry}
            onFallback={() => setUsingFallback(true)}
          />
          {stlGeometry && (
            <HptModel
              geometry={stlGeometry}
              heatmapMode={heatmapMode}
              onBBoxReady={setBBox}
            />
          )}
          {usingFallback && (
            <ProceduralBlade heatmapMode={heatmapMode} />
          )}

          <Grid
            args={[30, 30]}
            cellColor="#22304a"
            sectionColor="#33507a"
            fadeDistance={40}
            infiniteGrid
          />
          <OrbitControls
            enablePan enableZoom enableRotate
            minDistance={2} maxDistance={40}
          />
        </Canvas>
      </div>

      {/* Temperature legend */}
      <ColorLegend minT={bbox.minT || 850} maxT={bbox.maxT || 1450} />

      <div style={{
        position: 'absolute', bottom: 10, left: 12,
        fontSize: '0.72rem', color: 'var(--muted)', pointerEvents: 'none',
      }}>
        {stlGeometry
          ? 'GE EEE HPT (hpt.STL) · drag=rotate · scroll=zoom · right-drag=pan'
          : usingFallback
            ? 'Procedural demonstration blade (STL not loaded)'
            : 'Loading…'}
      </div>
    </div>
  )
}
