import { useEffect, useState, type ReactNode } from 'react'
import { NavLink, useNavigate, useParams } from 'react-router-dom'
import { useHealth, useRuns } from '../api/hooks'

const STEPS: { to: string; step: string; label: string }[] = [
  { to: '/onboarding', step: '1', label: 'Onboarding' },
  { to: '/scenarios', step: '2', label: 'Scenario studio' },
  { to: '/runs/new', step: '3', label: 'Run designer' },
  { to: '/runs', step: '4', label: 'Runs & monitor' },
]

type Theme = 'light' | 'dark' | null

function useTheme(): [Theme, () => void] {
  const [theme, setTheme] = useState<Theme>(
    () => (localStorage.getItem('leb-theme') as Theme) ?? null,
  )
  useEffect(() => {
    if (theme) {
      document.documentElement.dataset.theme = theme
      localStorage.setItem('leb-theme', theme)
    } else {
      delete document.documentElement.dataset.theme
    }
  }, [theme])
  const toggle = () => {
    const system = window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
    const current = theme ?? system
    setTheme(current === 'dark' ? 'light' : 'dark')
  }
  return [theme, toggle]
}

function HealthBadge() {
  const health = useHealth()
  const ok = health.data?.status === 'ok'
  const color = health.isError ? 'var(--critical)' : ok ? 'var(--good)' : 'var(--warning)'
  const label = health.isError ? 'API unreachable' : ok ? 'API healthy' : 'API degraded'
  return (
    <span className="badge" role="status" title="GET /health, refreshed every 15 s">
      <span className="dot" style={{ background: color }} />
      {label}
    </span>
  )
}

/** Run context switcher: jump between the monitor/results of any known run. */
function RunSwitcher() {
  const runs = useRuns()
  const navigate = useNavigate()
  const { runId } = useParams()
  if (!runs.data?.length) return null
  return (
    <label className="field" style={{ marginBottom: 0 }}>
      <span>Run context</span>
      <select
        value={runId ?? ''}
        onChange={(e) => {
          if (e.target.value) navigate(`/runs/${e.target.value}/results`)
        }}
      >
        <option value="">Select a run…</option>
        {runs.data.map((r) => (
          <option key={r.run_id} value={r.run_id}>
            {r.run_id} ({r.trials} trials)
          </option>
        ))}
      </select>
    </label>
  )
}

export function AppShell({ children }: { children: ReactNode }) {
  const [, toggleTheme] = useTheme()
  return (
    <div className="shell">
      <nav className="nav" aria-label="Primary">
        <div className="nav-brand">
          Live Eval <span className="bench">Bench</span>
        </div>
        <div className="nav-sub">gemini-live-2.5-flash · vertex</div>
        {STEPS.map((s) => (
          <NavLink
            key={s.to}
            to={s.to}
            end={s.to === '/runs'}
            className={({ isActive }) => `nav-link${isActive ? ' active' : ''}`}
          >
            <span className="nav-step">{s.step}</span>
            {s.label}
          </NavLink>
        ))}
        <NavLink to="/guide" className={({ isActive }) => `nav-link${isActive ? ' active' : ''}`}>
          <span className="nav-step">?</span>
          Guide
        </NavLink>
        <div className="nav-foot">
          <RunSwitcher />
          <HealthBadge />
          <button type="button" className="btn" onClick={toggleTheme}>
            Switch theme
          </button>
        </div>
      </nav>
      <main className="main">{children}</main>
    </div>
  )
}
