import { AlertTriangle } from 'lucide-react'

const DEFAULT_ITEMS = [
  'These models are data-driven interpolators trained on a 307,200-point IR measurement dataset. Low test error does not constitute physical validation.',
  'PDE (physics) loss is disabled — the effective diffusivity D_eff is unconfirmed and hole diameter D is unknown.',
  'Coordinates are dimensionless (x/D, y/D). Physical coordinates in mm cannot be recovered because D is unknown.',
  'Models are trained on a flat-plate three-hole film-cooling geometry only. Results do not generalise to other geometries.',
  'η < 0 predictions are physically plausible and may occur.',
  'Extrapolated predictions (outside the training domain bounding box) carry additional uncertainty.',
]

/**
 * Renders a yellow banner listing scientific limitations.
 * @param {string[]} [items]  Override the default limitation list.
 */
export default function ScientificLimitations({ items = DEFAULT_ITEMS }) {
  return (
    <div className="limitations-banner">
      <div className="flex items-center gap-2 mb-3">
        <AlertTriangle size={16} className="text-yellow-400 shrink-0" />
        <h3 className="text-sm font-semibold text-yellow-300 uppercase tracking-wide">
          Scientific Limitations
        </h3>
      </div>
      <ul className="space-y-1.5 pl-1">
        {items.map((item, i) => (
          <li key={i} className="flex items-start gap-2 text-xs text-yellow-200/80">
            <span className="mt-0.5 text-yellow-500 shrink-0">•</span>
            {item}
          </li>
        ))}
      </ul>
    </div>
  )
}
