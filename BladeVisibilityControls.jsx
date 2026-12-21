/**
 * BladeVisibilityControls — toggle visibility of individual blade rows.
 */
import { Eye, EyeOff, RotateCcw } from 'lucide-react'

const BLADE_META = {
  stator1: { label: 'Stator 1', dot: '#38bdf8' },
  rotor1:  { label: 'Rotor 1',  dot: '#34d399' },
  stator2: { label: 'Stator 2', dot: '#f59e0b' },
  rotor2:  { label: 'Rotor 2',  dot: '#f87171' },
}

export default function BladeVisibilityControls({
  visibility,
  onToggle,
  onShowAll,
  onReset,
}) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      {Object.entries(BLADE_META).map(([key, meta]) => {
        const isVisible = visibility[key] !== false
        return (
          <button
            key={key}
            onClick={() => onToggle(key)}
            className="btn-secondary text-xs gap-1.5"
            style={isVisible ? { borderColor: meta.dot + '80', color: meta.dot } : { opacity: 0.45 }}
            title={`${isVisible ? 'Hide' : 'Show'} ${meta.label}`}
          >
            <span className="w-2 h-2 rounded-full inline-block" style={{ background: meta.dot }} />
            {meta.label}
            {isVisible
              ? <Eye size={11} />
              : <EyeOff size={11} className="text-slate-600" />}
          </button>
        )
      })}

      <button onClick={onShowAll} className="btn-ghost text-xs">
        Show all
      </button>

      <button onClick={onReset} className="btn-secondary text-xs gap-1.5 ml-auto">
        <RotateCcw size={13} />
        Reset view
      </button>
    </div>
  )
}
