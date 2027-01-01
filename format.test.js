import { describe, it, expect } from 'vitest'
import { fmt, fmtR2, fmtParam, modelLabel, stageLabel, stageBadgeClass } from './format'

describe('fmt', () => {
  it('formats a finite number to given decimals', () => {
    expect(fmt(0.123456, 4)).toBe('0.1235')
  })
  it('returns em-dash for null', () => {
    expect(fmt(null)).toBe('—')
  })
  it('returns em-dash for Infinity', () => {
    expect(fmt(Infinity)).toBe('—')
  })
})

describe('fmtR2', () => {
  it('formats R² to 4 decimal places', () => {
    expect(fmtR2(0.7472)).toBe('0.7472')
  })
  it('handles negative R²', () => {
    expect(fmtR2(-0.062)).toBe('-0.0620')
  })
  it('returns em-dash for null', () => {
    expect(fmtR2(null)).toBe('—')
  })
})

describe('fmtParam', () => {
  it('formats thousands with K suffix', () => {
    expect(fmtParam(83073)).toBe('83.1 K')
  })
  it('formats millions with M suffix', () => {
    expect(fmtParam(1_500_000)).toBe('1.5 M')
  })
  it('returns em-dash for null', () => {
    expect(fmtParam(null)).toBe('—')
  })
})

describe('modelLabel', () => {
  it('maps br1_combined to a human label', () => {
    expect(modelLabel('br1_combined')).toContain('BR=1')
  })
  it('falls back to the raw id for unknown models', () => {
    expect(modelLabel('unknown_model')).toBe('unknown_model')
  })
})

describe('stageLabel', () => {
  it('maps baseline', () => { expect(stageLabel('baseline')).toBe('Baseline') })
  it('maps improvement', () => { expect(stageLabel('improvement')).toBe('Improvement') })
  it('maps optimisation', () => { expect(stageLabel('optimisation')).toBe('Optimisation') })
})

describe('stageBadgeClass', () => {
  it('baseline returns badge-gray', () => { expect(stageBadgeClass('baseline')).toBe('badge-gray') })
  it('improvement returns badge-blue', () => { expect(stageBadgeClass('improvement')).toBe('badge-blue') })
  it('optimisation returns badge-green', () => { expect(stageBadgeClass('optimisation')).toBe('badge-green') })
})
