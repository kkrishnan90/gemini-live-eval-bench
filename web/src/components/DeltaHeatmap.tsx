import type { DeltasResponse } from '../api/types'
import { fmtPct } from '../lib/format'
import { divergingColor, divergingInk } from '../lib/palette'

export interface DeltaGrid {
  configs: string[]
  conditions: string[]
  dims: string[]
}

/** Parse the `${config}:${dim}:${condition}` cell keys into grid axes. */
export function deltaGrid(deltas: DeltasResponse): DeltaGrid {
  const configs = new Set<string>()
  const dims = new Set<string>()
  const conditions = new Set<string>()
  for (const key of Object.keys(deltas.cells)) {
    const [config, dim, condition] = key.split(':')
    if (config && dim && condition) {
      configs.add(config)
      dims.add(dim)
      conditions.add(condition)
    }
  }
  return {
    configs: [...configs].sort(),
    dims: [...dims].sort(),
    conditions: [...conditions].sort(),
  }
}

interface Props {
  deltas: DeltasResponse
  dim: string
  dark: boolean
  onSelectCell?: (config: string, condition: string) => void
}

/**
 * Perturbation Δ heatmap (§10): mean clean→condition delta per config, on the
 * dataviz diverging blue↔red pair with a neutral gray midpoint. Holm-corrected
 * significance is marked with an asterisk AND stated in the cell tooltip, so
 * significance is never color-alone.
 */
export function DeltaHeatmap({ deltas, dim, dark, onSelectCell }: Props) {
  const grid = deltaGrid(deltas)
  const domain = Math.max(0.05, ...Object.values(deltas.cells).map((c) => Math.abs(c.mean_delta)))
  return (
    <div className="stack" style={{ gap: 8 }}>
      <table className="heatmap" aria-label={`Perturbation delta heatmap (${dim})`}>
        <thead>
          <tr>
            <th scope="col">Config</th>
            {grid.conditions.map((c) => (
              <th key={c} scope="col">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {grid.configs.map((config) => (
            <tr key={config}>
              <th scope="row" className="mono">
                {config}
              </th>
              {grid.conditions.map((condition) => {
                const cell = deltas.cells[`${config}:${dim}:${condition}`]
                if (!cell) {
                  return (
                    <td
                      key={condition}
                      className="cell muted"
                      style={{ background: 'var(--surface-2)' }}
                    >
                      —
                    </td>
                  )
                }
                const label = `${fmtPct(cell.mean_delta)}${cell.significant ? ' *' : ''}`
                return (
                  <td
                    key={condition}
                    className="cell"
                    style={{
                      background: divergingColor(cell.mean_delta, domain, dark),
                      color: divergingInk(cell.mean_delta, domain, dark),
                    }}
                    title={
                      `Δ pass@1 vs clean = ${fmtPct(cell.mean_delta)} over ${cell.n_pairs} paired scenarios · ` +
                      `p=${cell.p_raw.toFixed(4)}, Holm-adjusted p=${cell.p_adjusted.toFixed(4)} → ` +
                      (cell.significant ? 'significant' : 'not significant') +
                      ` at α=${deltas.alpha}`
                    }
                    onClick={() => onSelectCell?.(config, condition)}
                  >
                    {label}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="small muted" style={{ margin: 0 }}>
        Δ = condition − clean pass@1, paired at scenario level. * = significant after
        Holm–Bonferroni across the whole config × metric grid (α={deltas.alpha},{' '}
        {deltas.n_permutations.toLocaleString()} sign-flip permutations). Blue = better under
        perturbation, red = worse, gray = no change.
      </p>
    </div>
  )
}
