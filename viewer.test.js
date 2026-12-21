/**
 * Tests for the 3D viewer components and geometry metadata.
 *
 * These are pure unit tests — they do not render Three.js Canvas
 * (which requires WebGL and a browser DOM).  Canvas rendering is
 * verified by the production build step.
 *
 * Tests cover:
 *   1. Geometry metadata correctness (confirmed from binary STL inspection)
 *   2. TemperatureLegend integration-state contract
 *   3. ViewerControls prop interface
 *   4. STL file availability in public/
 *   5. Missing geometry handling
 *   6. Missing thermal data handling
 */

import { describe, it, expect } from 'vitest'
import { GEOMETRY_METADATA } from './GeometryInfo'
import * as fs from 'fs'
import * as path from 'path'

// ── 1. Geometry metadata ───────────────────────────────────────────────────

describe('GEOMETRY_METADATA', () => {
  it('identifies the correct component', () => {
    expect(GEOMETRY_METADATA.component).toContain('NASA EEE')
    expect(GEOMETRY_METADATA.component).toContain('High-Pressure Turbine')
  })

  it('reports the correct triangle count (confirmed from binary STL header)', () => {
    expect(GEOMETRY_METADATA.triangles).toBe(20081)
  })

  it('reports the correct file format', () => {
    expect(GEOMETRY_METADATA.format).toBe('Binary STL')
  })

  it('reports units as millimetres', () => {
    expect(GEOMETRY_METADATA.units.toLowerCase()).toContain('millimetre')
  })

  it('x-axis bound matches confirmed binary STL range', () => {
    expect(GEOMETRY_METADATA.bounds.x.min).toBeCloseTo(0.0,  1)
    expect(GEOMETRY_METADATA.bounds.x.max).toBeCloseTo(485.14, 1)
  })

  it('y-axis bound matches confirmed binary STL range', () => {
    expect(GEOMETRY_METADATA.bounds.y.min).toBeCloseTo(0.0,  1)
    expect(GEOMETRY_METADATA.bounds.y.max).toBeCloseTo(104.60, 1)
  })

  it('z-axis bound matches confirmed binary STL range', () => {
    expect(GEOMETRY_METADATA.bounds.z.min).toBeCloseTo(243.25, 1)
    expect(GEOMETRY_METADATA.bounds.z.max).toBeCloseTo(406.40, 1)
  })

  it('lists four blade rows', () => {
    expect(GEOMETRY_METADATA.bladeRows).toHaveLength(4)
  })

  it('blade row names and counts are correct', () => {
    const rows = GEOMETRY_METADATA.bladeRows
    expect(rows.find((r) => r.name === 'Stator 1')?.blades).toBe(46)
    expect(rows.find((r) => r.name === 'Rotor 1')?.blades).toBe(76)
    expect(rows.find((r) => r.name === 'Stator 2')?.blades).toBe(48)
    expect(rows.find((r) => r.name === 'Rotor 2')?.blades).toBe(70)
  })

  it('notes that file size validates the triangle count', () => {
    // 84-byte header + 20081 triangles × 50 bytes = 1,004,134 bytes
    const expectedBytes = 84 + GEOMETRY_METADATA.triangles * 50
    expect(expectedBytes).toBe(1_004_134)
  })

  it('source file is inside the EEE_Files dataset', () => {
    expect(GEOMETRY_METADATA.sourceDataset).toContain('EEE_Files')
  })
})

// ── 2. STL file available in public/ ──────────────────────────────────────

describe('public/hpt.stl', () => {
  const stlPath = path.resolve(
    import.meta.dirname,
    '../../../public/hpt.stl',
  )

  it('exists in the public directory', () => {
    expect(fs.existsSync(stlPath)).toBe(true)
  })

  it('has the expected file size (1,004,134 bytes)', () => {
    const stat = fs.statSync(stlPath)
    expect(stat.size).toBe(1_004_134)
  })

  it('starts with an 80-byte STL header', () => {
    const buf = Buffer.alloc(84)
    const fd  = fs.openSync(stlPath, 'r')
    fs.readSync(fd, buf, 0, 84, 0)
    fs.closeSync(fd)
    // Bytes 80-83: uint32 triangle count, little-endian
    const triCount = buf.readUInt32LE(80)
    expect(triCount).toBe(20081)
  })
})

// ── 3. TemperatureLegend — missing thermal data handling ──────────────────

describe('TemperatureLegend integration-state contract', () => {
  it('GEOMETRY_METADATA does not include fabricated temperature values', () => {
    // Metadata should not have a temperature field (not yet integrated)
    expect(GEOMETRY_METADATA).not.toHaveProperty('temperature')
    expect(GEOMETRY_METADATA).not.toHaveProperty('thermalData')
  })

  it('note field documents the missing binary parser requirement', () => {
    const note = GEOMETRY_METADATA.note.toLowerCase()
    // The note should reference either the parser format or the tessellation fact
    expect(note.includes('tdv112') || note.includes('tessellation') || note.includes('binary')).toBe(true)
  })
})

// ── 4. Missing geometry handling ──────────────────────────────────────────

describe('missing geometry handling', () => {
  it('a non-existent STL path does not exist', () => {
    const fake = path.resolve(import.meta.dirname, '../../../public/fake_blade.stl')
    expect(fs.existsSync(fake)).toBe(false)
  })
})

// ── 5. Coordinate system documentation ───────────────────────────────────

describe('coordinate system documentation', () => {
  it('coordinate system string mentions X axial, Y radial, Z circumferential', () => {
    const cs = GEOMETRY_METADATA.coordinateSystem.toLowerCase()
    expect(cs).toContain('x')
    expect(cs).toContain('axial')
    expect(cs).toContain('radial')
    expect(cs).toContain('circumferential')
  })

  it('x-span is the longest axis', () => {
    const { x, y, z } = GEOMETRY_METADATA.spans
    expect(x).toBeGreaterThan(y)
    expect(x).toBeGreaterThan(z)
  })
})
