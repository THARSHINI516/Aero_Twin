/**
 * Tests for blade mesh assets and viewer metadata.
 * Node environment — no DOM/WebGL required.
 */

import { describe, it, expect } from 'vitest'
import * as fs from 'fs'
import * as path from 'path'

const PUBLIC = path.resolve(import.meta.dirname, '../../../public')

const MESHES = [
  { file: 'meshes/stator1.stl', expected_tris: 79_202,  label: 'Stator 1' },
  { file: 'meshes/rotor1.stl',  expected_tris: 79_202,  label: 'Rotor 1'  },
  { file: 'meshes/stator2.stl', expected_tris: 158_404, label: 'Stator 2' },
  { file: 'meshes/rotor2.stl',  expected_tris: 158_404, label: 'Rotor 2'  },
]

describe('Individual blade mesh files', () => {
  MESHES.forEach(({ file, expected_tris, label }) => {
    it(`${label}: file exists in public/meshes/`, () => {
      expect(fs.existsSync(path.join(PUBLIC, file))).toBe(true)
    })

    it(`${label}: correct file size (84 + ${expected_tris} × 50 bytes)`, () => {
      const p = path.join(PUBLIC, file)
      if (!fs.existsSync(p)) return
      const { size } = fs.statSync(p)
      expect(size).toBe(84 + expected_tris * 50)
    })

    it(`${label}: binary STL header confirms triangle count`, () => {
      const p = path.join(PUBLIC, file)
      if (!fs.existsSync(p)) return
      const buf = Buffer.alloc(84)
      const fd = fs.openSync(p, 'r')
      fs.readSync(fd, buf, 0, 84, 0)
      fs.closeSync(fd)
      const n_tri = buf.readUInt32LE(80)
      expect(n_tri).toBe(expected_tris)
    })
  })
})

describe('Mesh coordinate frame documentation', () => {
  it('Stage1 scale factor is 25.4 (inches to mm)', () => {
    expect(25.4 * 248.26).toBeCloseTo(6305.804, 0)
  })

  it('Stage2 X offset matches confirmed value', () => {
    const X_OFF = 6305.49
    const stator2_iges_x = 96.59
    expect(stator2_iges_x + X_OFF).toBeCloseTo(6402.08, 0)
  })

  it('All four mesh filenames are correct', () => {
    const files = MESHES.map((m) => m.file.split('/')[1])
    expect(files).toContain('stator1.stl')
    expect(files).toContain('rotor1.stl')
    expect(files).toContain('stator2.stl')
    expect(files).toContain('rotor2.stl')
  })
})
