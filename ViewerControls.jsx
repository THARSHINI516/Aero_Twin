import { RotateCcw, Grid3x3, Axis3d, ZoomIn, ZoomOut, Move } from 'lucide-react'

/**
 * Control strip for the 3D viewer.
 * @param {{ onReset, showGrid, onToggleGrid, showAxes, onToggleAxes }} props
 */
export default function ViewerControls({ onReset, showGrid, onToggleGrid, showAxes, onToggleAxes }) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <button
        onClick={onReset}
        className="btn-secondary text-xs gap-1.5"
        title="Reset camera to default view"
      >
        <RotateCcw size={13} />
        Reset View
      </button>

      <button
        onClick={onToggleGrid}
        className={`btn-secondary text-xs gap-1.5 ${showGrid ? 'text-accent border-accent/50' : ''}`}
        title="Toggle grid plane"
      >
        <Grid3x3 size={13} />
        {showGrid ? 'Hide Grid' : 'Show Grid'}
      </button>

      <button
        onClick={onToggleAxes}
        className={`btn-secondary text-xs gap-1.5 ${showAxes ? 'text-accent border-accent/50' : ''}`}
        title="Toggle coordinate axes"
      >
        <Axis3d size={13} />
        {showAxes ? 'Hide Axes' : 'Show Axes'}
      </button>

      <div className="ml-auto flex items-center gap-3 text-xs text-slate-500">
        <span className="flex items-center gap-1"><Move size={11} /> Drag to rotate</span>
        <span className="flex items-center gap-1"><ZoomIn size={11} /> Scroll to zoom</span>
        <span className="flex items-center gap-1"><Move size={11} /> Right-drag to pan</span>
      </div>
    </div>
  )
}
