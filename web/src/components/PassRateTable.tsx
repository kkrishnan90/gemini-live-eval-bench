import type { CellResult, PassRatesOut } from '../api/types'
import { fmtPct } from '../lib/format'

/** Inline CI whisker on a fixed 0–1 scale: point estimate + 95% CI range. */
export function CiWhisker({
  value,
  ci,
  color = 'var(--accent)',
}: {
  value: number
  ci?: [number, number] | null
  color?: string
}) {
  const w = 72
  const h = 12
  const x = (v: number) => Math.max(0, Math.min(1, v)) * (w - 4) + 2
  return (
    <svg
      className="ci-whisker"
      width={w}
      height={h}
      role="img"
      aria-label={ci ? `95% CI ${fmtPct(ci[0])} to ${fmtPct(ci[1])}` : 'no CI'}
    >
      <line x1={2} y1={h / 2} x2={w - 2} y2={h / 2} stroke="var(--grid)" strokeWidth={1} />
      {ci && (
        <line
          x1={x(ci[0])}
          y1={h / 2}
          x2={x(ci[1])}
          y2={h / 2}
          stroke={color}
          strokeWidth={3}
          strokeLinecap="round"
          opacity={0.45}
        />
      )}
      <circle cx={x(value)} cy={h / 2} r={3} fill={color} />
    </svg>
  )
}

function StatCell({
  rates,
  stat,
  color,
  config,
  condition,
  onClick,
}: {
  rates: PassRatesOut
  stat: 'pass@1' | 'pass@k' | 'pass^k'
  color: string
  config: string
  condition: string
  onClick?: () => void
}) {
  const value = rates[stat]
  const ci = rates.ci?.[stat] ?? null
  return (
    <td>
      <button
        type="button"
        className="stat-link mono"
        onClick={onClick}
        aria-label={`Open trials for ${stat}, ${config} ${condition}`}
      >
        {fmtPct(value)}
      </button>
      <CiWhisker value={value} ci={ci} color={color} />
    </td>
  )
}

export interface PassRateTableProps {
  cells: CellResult[]
  dim: 'eva_a' | 'eva_x' | 'eva_s'
  colorFor: (configId: string) => string
  onDrillIn?: (cell: CellResult, stat: string) => void
}

/**
 * §10 results table: pass@1/@k/^k with 95% cluster-bootstrap CI whiskers and
 * the reliability gap (pass@k − pass^k) per config × condition cell.
 */
export function PassRateTable({ cells, dim, colorFor, onDrillIn }: PassRateTableProps) {
  const rows = cells.filter((c) => Boolean(c[dim]))
  if (rows.length === 0)
    return <p className="muted small">Nothing scored for this dimension yet.</p>
  return (
    <table className="data" aria-label={`${dim} pass rates`}>
      <thead>
        <tr>
          <th>Config</th>
          <th>Condition</th>
          <th>pass@1</th>
          <th>pass@k</th>
          <th>pass^k</th>
          <th>Reliability gap</th>
          <th>N × k</th>
          <th>
            <span className="sr-only">Trial report</span>
          </th>
        </tr>
      </thead>
      <tbody>
        {rows.map((cell) => {
          const rates = cell[dim] as PassRatesOut
          const color = colorFor(cell.agent_config_id)
          return (
            <tr key={`${cell.agent_config_id}:${cell.condition}`}>
              <td>
                <span
                  className="swatch"
                  style={{
                    display: 'inline-block',
                    width: 10,
                    height: 10,
                    borderRadius: 2,
                    background: color,
                    marginRight: 6,
                  }}
                />
                <span className="mono">{cell.agent_config_id}</span>
              </td>
              <td>{cell.condition}</td>
              <StatCell
                rates={rates}
                stat="pass@1"
                color={color}
                config={cell.agent_config_id}
                condition={cell.condition}
                onClick={() => onDrillIn?.(cell, 'pass@1')}
              />
              <StatCell
                rates={rates}
                stat="pass@k"
                color={color}
                config={cell.agent_config_id}
                condition={cell.condition}
                onClick={() => onDrillIn?.(cell, 'pass@k')}
              />
              <StatCell
                rates={rates}
                stat="pass^k"
                color={color}
                config={cell.agent_config_id}
                condition={cell.condition}
                onClick={() => onDrillIn?.(cell, 'pass^k')}
              />
              <td>
                <strong
                  className="mono"
                  style={{ color: rates.reliability_gap > 0.2 ? 'var(--critical)' : undefined }}
                >
                  {fmtPct(rates.reliability_gap)}
                </strong>
              </td>
              <td className="muted">
                {rates.n_scenarios} × {rates.k}
                {rates.ragged ? ' (ragged)' : ''}
              </td>
              <td>
                <button type="button" className="btn" onClick={() => onDrillIn?.(cell, 'pass@1')}>
                  View trial report →
                </button>
              </td>
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}
