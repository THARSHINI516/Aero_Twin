/**
 * HPTViewer — shows the full hpt.STL assembly using the pure-canvas STLViewer.
 * Zero Three.js / r3f dependencies.
 */

import { useRef } from 'react'
import STLViewer from './STLViewer'

export default function HPTViewer({
  controlsRef,
  thermalData = null,
  className   = '',
  showGrid    = true,
  showAxes    = true,
}) {
  return (
    <STLViewer
      url="/hpt.stl"
      colour="#8899bb"
      label="NASA EEE HPT Assembly"
      height={540}
      className={className}
    />
  )
}
