import { Wind, Database, Cpu, FlaskConical, AlertTriangle } from 'lucide-react'
import PageHeader from '../components/layout/PageHeader'
import ScientificLimitations from '../components/common/ScientificLimitations'

function Section({ icon: Icon, title, children }) {
  return (
    <div className="card space-y-3">
      <div className="flex items-center gap-2">
        <Icon size={16} className="text-accent" />
        <h2 className="text-sm font-semibold text-slate-200">{title}</h2>
      </div>
      <div className="text-sm text-slate-400 space-y-2">{children}</div>
    </div>
  )
}

export default function About() {
  return (
    <div className="space-y-8">
      <PageHeader
        title="About AeroTwin"
        description="Project overview, dataset information, and scientific context."
      />

      <Section icon={Wind} title="Project Overview">
        <p>
          AeroTwin is a Physics-Informed Neural Networks (PINN) research platform for
          aerodynamic digital twins. The current release implements data-driven models
          for IR film-cooling effectiveness prediction on a flat-plate three-hole
          film-cooling geometry.
        </p>
        <p>
          The backend is built with <strong className="text-slate-300">FastAPI</strong> and{' '}
          <strong className="text-slate-300">PyTorch</strong>. The frontend is built with{' '}
          <strong className="text-slate-300">React</strong>,{' '}
          <strong className="text-slate-300">Vite</strong>, and{' '}
          <strong className="text-slate-300">Tailwind CSS</strong>.
        </p>
      </Section>

      <Section icon={Database} title="Dataset">
        <p>
          Training data comes from a NASA IR thermography dataset of film-cooling
          effectiveness measurements. The dataset contains 307,200 spatial measurement
          points per blowing-ratio condition.
        </p>
        <ul className="list-disc pl-5 space-y-1">
          <li>Blowing Ratio BR=1 and BR=2 are separately modelled.</li>
          <li>Spatial block split (8×4 grid) used to prevent data leakage.</li>
          <li>Coordinates are stored as dimensionless x/D and y/D values.</li>
          <li>Hole diameter D and mainstream velocity U are not in the data files,
              so coordinates cannot be recovered in physical units.</li>
        </ul>
      </Section>

      <Section icon={Cpu} title="Model Architecture">
        <p>
          Three models are currently registered. All are purely data-driven —
          PDE (physics) loss is disabled because the effective diffusivity D_eff
          is unconfirmed.
        </p>
        <div className="overflow-x-auto mt-2">
          <table className="w-full text-xs text-left">
            <thead>
              <tr className="border-b border-surface-border">
                <th className="table-header">Model</th>
                <th className="table-header">Architecture</th>
                <th className="table-header">Test R²</th>
                <th className="table-header">Status</th>
              </tr>
            </thead>
            <tbody>
              <tr className="border-b border-surface-border/50">
                <td className="table-cell font-mono text-accent">br1_combined</td>
                <td className="table-cell">6×128 tanh</td>
                <td className="table-cell font-mono">0.5699</td>
                <td className="table-cell"><span className="badge-green">Val-selected</span></td>
              </tr>
              <tr className="border-b border-surface-border/50">
                <td className="table-cell font-mono text-accent">br1_fourier</td>
                <td className="table-cell">4×128 tanh + Fourier-18D</td>
                <td className="table-cell font-mono">0.7472</td>
                <td className="table-cell"><span className="badge-yellow">Test-best</span></td>
              </tr>
              <tr>
                <td className="table-cell font-mono text-accent">br2_fourier</td>
                <td className="table-cell">4×128 tanh + Fourier-18D</td>
                <td className="table-cell font-mono">0.3234</td>
                <td className="table-cell"><span className="badge-green">Val-selected</span></td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="text-xs text-slate-500 mt-2">
          br1_fourier R²=0.7472 was achieved on the held-out test split but
          the model was not validation-selected. Test-set optimism cannot be
          ruled out.
        </p>
      </Section>

      <Section icon={FlaskConical} title="Fourier Features">
        <p>
          Fourier models encode raw (x/D, y/D) coordinates into an 18-dimensional
          feature vector using random Fourier features (seed=123, fourier_dim=8):
        </p>
        <code className="block font-mono text-xs text-sky-300 bg-navy-800 rounded p-3 mt-1">
          z = [x/D, y/D, sin(B·x), cos(B·x)]   where B ~ N(0,1) ∈ ℝ⁸ˣ²
        </code>
        <p>
          The 18-D features are z-score normalised before input to the network.
          Normalisation statistics are embedded in the checkpoint file
          (best_fourier_v2.pt) so they are always consistent with training.
        </p>
      </Section>

      <Section icon={AlertTriangle} title="Research Status">
        <p>
          This platform is a <strong className="text-slate-300">research prototype</strong>.
          The models are data-driven interpolators trained on a single experimental
          dataset. They have not been independently validated against physical
          measurements or CFD simulations.
        </p>
        <p>
          Results must not be used for engineering decisions without independent
          validation.
        </p>
      </Section>

      <ScientificLimitations />
    </div>
  )
}
