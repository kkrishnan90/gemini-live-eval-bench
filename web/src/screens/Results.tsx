import { useEffect, useMemo, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Link, useParams } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { apiGet, apiSend } from '../api/client'
import { useAgentConfigs, useDeltas, useResults, useTrial } from '../api/hooks'
import type { CellResult, PassRatesOut, TrialDetail } from '../api/types'
import { DeltaHeatmap } from '../components/DeltaHeatmap'
import { PassRateTable } from '../components/PassRateTable'
import { fmtPct } from '../lib/format'
import { seriesColor } from '../lib/palette'
import { useIsDark } from '../lib/useIsDark'

interface TrialPassRecord {
  trial_id: string
  scenario_id: string
  eva_a: boolean | null
  eva_x: boolean | null
  eva_s?: boolean | null
  metrics: Record<string, boolean> | null
}

interface RecomputeResponse {
  run_id: string
  thresholds: Record<string, number>
  persisted: boolean
  per_trial: TrialPassRecord[]
  cells: CellResult[]
}

/** Trial ids embed `{run}-{config}-{scenario}-{cond}-t{n}` (orchestrator fanout).
 *
 * With `ctx` (run id + the record's scenario id) the id is matched EXACTLY
 * against the orchestrator format, so a config id that happens to be a
 * suffix of another config id — or to appear inside the run id — can never
 * pull another cell's trials into the drill-down. Without `ctx` the legacy
 * substring heuristic applies (kept for callers that lack the scenario id).
 */
export function trialInCell(
  trialId: string,
  configId: string,
  condition: string,
  ctx?: { runId: string; scenarioId: string },
): boolean {
  if (ctx) {
    const prefix = `${ctx.runId}-${configId}-${ctx.scenarioId}-${condition}-t`
    return trialId.startsWith(prefix) && /^\d+$/.test(trialId.slice(prefix.length))
  }
  return trialId.includes(`-${configId}-`) && new RegExp(`-${condition}-t\\d+$`).test(trialId)
}

function listJoin(items: string[]): string {
  if (items.length <= 1) return items[0] ?? ''
  if (items.length === 2) return `${items[0]} and ${items[1]}`
  return `${items.slice(0, -1).join(', ')} and ${items.at(-1)}`
}

/** One plain-language sentence summarising which metrics sank a cell. */
export function aggregateFailureSentence(records: TrialPassRecord[]): string | null {
  const scored = records.filter((r) => r.metrics && Object.keys(r.metrics).length > 0)
  const n = scored.length
  if (n === 0) return null
  const failCounts = new Map<string, number>()
  const metricNames = new Set<string>()
  for (const r of scored) {
    for (const [metric, passed] of Object.entries(r.metrics!)) {
      metricNames.add(metric)
      if (!passed) failCounts.set(metric, (failCounts.get(metric) ?? 0) + 1)
    }
  }
  const failedAll = [...metricNames].filter((m) => (failCounts.get(m) ?? 0) === n)
  const failedSome = [...metricNames].filter((m) => {
    const c = failCounts.get(m) ?? 0
    return c > 0 && c < n
  })
  const trials = `${n} trial${n === 1 ? '' : 's'}`
  if (failedAll.length === 0 && failedSome.length === 0) return `All ${trials} passed every metric.`
  const clauses: string[] = []
  if (failedAll.length > 0) clauses.push(`All ${trials} failed ${listJoin(failedAll)}`)
  for (const m of failedSome) clauses.push(`${m} failed in ${failCounts.get(m)} of ${n}`)
  const anyFullPass = [...metricNames].some((m) => !failCounts.has(m))
  return `${clauses.join('; ')}${anyFullPass ? '; everything else passed.' : '.'}`
}

function GapCallout({ cells, dim }: { cells: CellResult[]; dim: 'eva_a' | 'eva_x' | 'eva_s' }) {
  const clean = cells.filter((c) => c.condition === 'clean' && Boolean(c[dim]))
  if (!clean.length) return null
  const worst = clean.reduce((a, b) =>
    (a[dim] as PassRatesOut).reliability_gap >= (b[dim] as PassRatesOut).reliability_gap ? a : b,
  )
  const rates = worst[dim] as PassRatesOut
  return (
    <div className="callout gap-callout">
      <strong>
        Reliability gap (clean, {worst.agent_config_id}):{' '}
        <span className="value mono">{fmtPct(rates.reliability_gap)}</span>
      </strong>
      <div className="small muted">
        pass@k {fmtPct(rates['pass@k'])} says "it can"; pass^k {fmtPct(rates['pass^k'])} says "it
        does, every time". The gap is the deployment-readiness number — a change that raises pass@1
        but widens this gap made the agent flakier, not better.
      </div>
    </div>
  )
}

function AbCompare({ cells, dim }: { cells: CellResult[]; dim: 'eva_a' | 'eva_x' | 'eva_s' }) {
  const configs = [...new Set(cells.map((c) => c.agent_config_id))]
  const [a, setA] = useState(configs[0] ?? '')
  const [b, setB] = useState(configs[1] ?? configs[0] ?? '')
  if (configs.length < 2)
    return <p className="small muted">Add a second agent config to A/B compare.</p>
  const cellFor = (config: string, condition: string) =>
    cells.find((c) => c.agent_config_id === config && c.condition === condition)?.[dim] ?? null
  const conditions = [...new Set(cells.map((c) => c.condition))]
  return (
    <div className="stack" style={{ gap: 10 }}>
      <div className="row">
        <label className="field" style={{ marginBottom: 0 }}>
          <span>Config A</span>
          <select value={a} onChange={(e) => setA(e.target.value)}>
            {configs.map((c) => (
              <option key={c}>{c}</option>
            ))}
          </select>
        </label>
        <label className="field" style={{ marginBottom: 0 }}>
          <span>Config B</span>
          <select value={b} onChange={(e) => setB(e.target.value)}>
            {configs.map((c) => (
              <option key={c}>{c}</option>
            ))}
          </select>
        </label>
      </div>
      <table className="data">
        <thead>
          <tr>
            <th>Condition</th>
            <th>A pass@1</th>
            <th>B pass@1</th>
            <th>B − A</th>
            <th>Verdict</th>
          </tr>
        </thead>
        <tbody>
          {conditions.map((condition) => {
            const ra = cellFor(a, condition)
            const rb = cellFor(b, condition)
            if (!ra || !rb) return null
            const diff = rb['pass@1'] - ra['pass@1']
            const ciA = ra.ci?.['pass@1']
            const ciWidth = ciA ? ciA[1] - ciA[0] : null
            const noise = ciWidth !== null && Math.abs(diff) < ciWidth
            return (
              <tr key={condition}>
                <td>{condition}</td>
                <td className="mono">{fmtPct(ra['pass@1'])}</td>
                <td className="mono">{fmtPct(rb['pass@1'])}</td>
                <td
                  className="mono"
                  style={{ color: diff < 0 ? 'var(--critical)' : 'var(--good-text)' }}
                >
                  {diff >= 0 ? '+' : ''}
                  {fmtPct(diff)}
                </td>
                <td className="small muted">
                  {noise ? 'within CI width — treat as noise' : 'exceeds CI width'}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

function DiagnosticsPanel({ runId, records }: { runId: string; records: TrialPassRecord[] }) {
  const dark = useIsDark()
  // Auto-load per-trial scores as soon as the panel mounts (60-trial cap).
  const load = useQuery({
    queryKey: ['run-trial-scores', runId],
    queryFn: async () => {
      const ids = records.map((r) => r.trial_id).slice(0, 60)
      const details = await Promise.all(
        ids.map((id) => apiGet<TrialDetail>(`/trials/${id}`).catch(() => null)),
      )
      return details.filter((d): d is TrialDetail => d !== null)
    },
    staleTime: Infinity,
  })

  const diagnostics = useMemo(() => {
    const latencies: number[] = []
    const means: Record<string, { sum: number; n: number }> = {}
    for (const t of load.data ?? []) {
      const diag = (t.scores as { diagnostics?: Record<string, number> } | null)?.diagnostics ?? {}
      for (const [key, value] of Object.entries(diag)) {
        if (typeof value !== 'number') continue
        if (key.includes('latency')) {
          latencies.push(value)
        } else {
          const bucket = (means[key] ??= { sum: 0, n: 0 })
          bucket.sum += value
          bucket.n += 1
        }
      }
    }
    // histogram latencies into 500 ms bins
    const bins = new Map<number, number>()
    for (const v of latencies) {
      const bin = Math.floor(v / 500) * 500
      bins.set(bin, (bins.get(bin) ?? 0) + 1)
    }
    const histogram = [...bins.entries()]
      .sort((x, y) => x[0] - y[0])
      .map(([bin, count]) => ({ bin: `${(bin / 1000).toFixed(1)}s`, count }))
    const meanRows = Object.entries(means).map(([key, { sum, n }]) => ({
      key,
      mean: sum / n,
      n,
    }))
    return { histogram, meanRows, nLatencies: latencies.length }
  }, [load.data])

  return (
    <div className="stack" style={{ gap: 10 }}>
      {load.isPending && (
        <p className="small muted">
          Loading per-trial scores for run {runId} (first 60 trials) to aggregate the diagnostic
          channel…
        </p>
      )}
      {load.data && diagnostics.nLatencies === 0 && diagnostics.meanRows.length === 0 && (
        <p className="small muted">
          No diagnostic scores present on these trials yet — diagnostics fill in once the judge
          pipeline scores latency and key-entity transcription.
        </p>
      )}
      {diagnostics.histogram.length > 0 && (
        <div>
          <p className="eyebrow">Response latency distribution ({diagnostics.nLatencies} turns)</p>
          <ResponsiveContainer width="100%" height={180}>
            <BarChart
              data={diagnostics.histogram}
              margin={{ top: 4, right: 8, left: -18, bottom: 0 }}
            >
              <CartesianGrid stroke="var(--grid)" vertical={false} />
              <XAxis
                dataKey="bin"
                tick={{ fontSize: 11, fill: 'var(--ink-muted)' }}
                stroke="var(--baseline)"
              />
              <YAxis
                tick={{ fontSize: 11, fill: 'var(--ink-muted)' }}
                stroke="var(--baseline)"
                allowDecimals={false}
              />
              <Tooltip
                cursor={{ fill: 'var(--surface-2)' }}
                contentStyle={{
                  background: 'var(--surface)',
                  border: '1px solid var(--border)',
                  fontSize: 12,
                }}
              />
              <Bar
                dataKey="count"
                fill={seriesColor(0, dark)}
                radius={[4, 4, 0, 0]}
                maxBarSize={28}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
      {diagnostics.meanRows.length > 0 && (
        <table className="data" style={{ maxWidth: 480 }}>
          <thead>
            <tr>
              <th>Signal</th>
              <th>Mean</th>
              <th>Trials</th>
            </tr>
          </thead>
          <tbody>
            {diagnostics.meanRows.map((r) => (
              <tr key={r.key}>
                <td className="mono">{r.key}</td>
                <td>{fmtPct(r.mean)}</td>
                <td className="muted">{r.n}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  )
}

/** Failing-metric chips + a muted count of the rest. */
function MetricChips({
  metrics,
  onFailClick,
}: {
  metrics: Record<string, boolean> | null
  onFailClick?: (metric: string) => void
}) {
  if (!metrics) return <span className="muted small">—</span>
  const failing = Object.entries(metrics).filter(([, ok]) => !ok)
  const passed = Object.keys(metrics).length - failing.length
  return (
    <span className="metric-chips">
      {failing.map(([metric]) => (
        <button
          key={metric}
          type="button"
          className="pass-pill fail chip-btn"
          onClick={() => onFailClick?.(metric)}
          title={`Show the judge's reasoning for ${metric}`}
        >
          ✕ {metric}
        </button>
      ))}
      {passed > 0 && <span className="small muted">+{passed} passed</span>}
    </span>
  )
}

/** One drill-panel row; expands to show the judge rationale per failing metric. */
function DrillRow({ record }: { record: TrialPassRecord }) {
  const [expanded, setExpanded] = useState(false)
  const trial = useTrial(expanded ? record.trial_id : undefined)
  const failing = Object.entries(record.metrics ?? {})
    .filter(([, ok]) => !ok)
    .map(([m]) => m)
  const rationales = ((trial.data?.scores as { rationales?: Record<string, string> } | null)
    ?.rationales ?? {}) as Record<string, string>
  return (
    <>
      <tr>
        <td>
          <button
            type="button"
            className="chevron-btn"
            aria-expanded={expanded}
            aria-label={`${expanded ? 'Hide' : 'Show'} judge reasoning for ${record.trial_id}`}
            onClick={() => setExpanded((v) => !v)}
          >
            {expanded ? '▾' : '▸'}
          </button>{' '}
          <Link className="mono" to={`/trials/${record.trial_id}`}>
            {record.trial_id}
          </Link>
        </td>
        <td className="mono">{record.scenario_id}</td>
        <td>
          <span className={`pass-pill ${record.eva_a ? 'pass' : 'fail'}`}>
            {record.eva_a === null ? '—' : record.eva_a ? 'PASS' : 'FAIL'}
          </span>
        </td>
        <td>
          <span className={`pass-pill ${record.eva_x ? 'pass' : 'fail'}`}>
            {record.eva_x === null ? '—' : record.eva_x ? 'PASS' : 'FAIL'}
          </span>
        </td>
        <td>
          <span className={`pass-pill ${record.eva_s ? 'pass' : 'fail'}`}>
            {record.eva_s === null ? '—' : record.eva_s ? 'PASS' : 'FAIL'}
          </span>
        </td>
        <td>
          <MetricChips metrics={record.metrics} onFailClick={() => setExpanded(true)} />
        </td>
      </tr>
      {expanded && (
        <tr className="drill-detail">
          <td colSpan={6}>
            {trial.isLoading && <p className="small muted">Loading judge rationales…</p>}
            {trial.isError && (
              <p className="small muted">Could not load this trial's scores from the API.</p>
            )}
            {trial.data && failing.length === 0 && (
              <p className="small muted">Every metric passed on this trial.</p>
            )}
            {trial.data &&
              failing.map((metric) => (
                <div key={metric} style={{ marginBottom: 6 }}>
                  <span className="pass-pill fail">✕ {metric}</span>{' '}
                  <span className="small muted">judge rationale</span>
                  <div className="rationale">
                    {rationales[metric] ?? 'No judge rationale recorded for this metric.'}
                  </div>
                </div>
              ))}
          </td>
        </tr>
      )}
    </>
  )
}

export function ResultsScreen() {
  const { runId } = useParams()
  const results = useResults(runId)
  const deltas = useDeltas(runId)
  const agentConfigs = useAgentConfigs()
  const dark = useIsDark()

  /** Map from config_id → model for the model badge. */
  const configModelMap = useMemo(() => {
    const map = new Map<string, string>()
    for (const envelope of agentConfigs.data ?? []) {
      if (envelope.config.model) map.set(envelope.config.config_id, envelope.config.model)
    }
    return map
  }, [agentConfigs.data])
  const [dim, setDim] = useState<'eva_a' | 'eva_x' | 'eva_s'>('eva_a')
  const [drillCell, setDrillCell] = useState<{ config: string; condition: string } | null>(null)
  const drillHeadingRef = useRef<HTMLParagraphElement | null>(null)
  const drillPanelRef = useRef<HTMLDivElement | null>(null)

  // Trial links behind every number (10.8): recompute with no overrides is a
  // read-only call (persist:false) that returns per-trial pass records
  // without touching stored thresholds — fetch it up front.
  const perTrial = useQuery<RecomputeResponse>({
    queryKey: ['per-trial', runId],
    queryFn: () =>
      apiSend<RecomputeResponse>(`/runs/${runId}/recompute-thresholds`, 'POST', {
        overrides: {},
        persist: false,
        resamples: 0,
        seed: 0,
      }),
    enabled: !!runId,
    staleTime: Infinity,
  })

  const configs = useMemo(
    () => [...new Set((results.data?.cells ?? []).map((c) => c.agent_config_id))],
    [results.data],
  )
  const colorFor = (configId: string) => seriesColor(Math.max(0, configs.indexOf(configId)), dark)

  const drillRecords = useMemo(() => {
    if (!drillCell || !perTrial.data) return []
    return perTrial.data.per_trial.filter((r) =>
      runId
        ? trialInCell(r.trial_id, drillCell.config, drillCell.condition, {
            runId,
            scenarioId: r.scenario_id,
          })
        : trialInCell(r.trial_id, drillCell.config, drillCell.condition),
    )
  }, [drillCell, perTrial.data, runId])

  const openDrill = (cell: CellResult) =>
    setDrillCell({ config: cell.agent_config_id, condition: cell.condition })

  useEffect(() => {
    if (!drillCell) return
    drillPanelRef.current?.scrollIntoView?.({ behavior: 'smooth', block: 'nearest' })
    drillHeadingRef.current?.focus()
  }, [drillCell])

  const failureSummary = useMemo(() => aggregateFailureSentence(drillRecords), [drillRecords])

  return (
    <div className="stack">
      <header>
        <p className="eyebrow">Step 5 · Read out</p>
        <h1 className="page-title">
          Results <span className="mono muted">{runId}</span>
        </h1>
        <p className="page-lede">
          pass@1 is the average call, pass@k the ceiling, pass^k the reliability. Click View trial
          report on any row to see every call behind the number, with pass/fail per metric and the
          judge's reasoning.
        </p>
      </header>

      {results.isLoading && <p className="muted">Computing aggregates…</p>}
      {results.isError && <div className="card">Could not load results for this run.</div>}

      {results.data && (
        <>
          <div className="row" role="group" aria-label="Dimension">
            <button
              type="button"
              className={`btn${dim === 'eva_a' ? ' primary' : ''}`}
              onClick={() => setDim('eva_a')}
            >
              EVA-A · Accuracy
            </button>
            <button
              type="button"
              className={`btn${dim === 'eva_x' ? ' primary' : ''}`}
              onClick={() => setDim('eva_x')}
            >
              EVA-X · Experience
            </button>
            <button
              type="button"
              className={`btn${dim === 'eva_s' ? ' primary' : ''}`}
              onClick={() => setDim('eva_s')}
            >
              EVA-S · Safety & Robustness
            </button>
            <span className="small muted">
              thresholds:{' '}
              {Object.entries(results.data.thresholds)
                .map(([k, v]) => `${k}≥${v}`)
                .join(' · ')}
            </span>
          </div>

          <GapCallout cells={results.data.cells} dim={dim} />

          <div className="card">
            <p className="eyebrow">Pass rates × 95% cluster-bootstrap CIs</p>
            <PassRateTable
              cells={results.data.cells}
              dim={dim}
              colorFor={colorFor}
              onDrillIn={openDrill}
            />
            <p className="small muted" style={{ marginBottom: 0 }}>
              CIs from {results.data.resamples.toLocaleString()} scenario-level bootstrap resamples
              (seed {results.data.seed}). Differences smaller than CI width are noise.
            </p>
          </div>

          {drillCell && (
            <div className="card" aria-label="Trial report" ref={drillPanelRef}>
              <div className="row">
                <p
                  className="eyebrow grow"
                  style={{ margin: 0 }}
                  tabIndex={-1}
                  ref={drillHeadingRef}
                >
                  Trial report — {drillCell.config}, {drillCell.condition} ({drillRecords.length}{' '}
                  trial{drillRecords.length === 1 ? '' : 's'})
                  {configModelMap.has(drillCell.config) && (
                    <span
                      className="badge mono"
                      style={{ marginLeft: 8, fontSize: '0.75em' }}
                      aria-label={`model: ${configModelMap.get(drillCell.config)}`}
                    >
                      {configModelMap.get(drillCell.config)}
                    </span>
                  )}
                </p>
                <button type="button" className="btn" onClick={() => setDrillCell(null)}>
                  Close
                </button>
              </div>
              {failureSummary && (
                <p className="small" style={{ marginTop: 4 }}>
                  {failureSummary}
                </p>
              )}
              {perTrial.isPending && <p className="muted small">Loading per-trial records…</p>}
              {perTrial.isError && (
                <p className="muted small">Could not load per-trial records for this run.</p>
              )}
              {perTrial.data && drillRecords.length === 0 && (
                <p className="muted small">No scored trials matched this cell.</p>
              )}
              {drillRecords.length > 0 && (
                <table className="data">
                  <thead>
                    <tr>
                      <th>Trial</th>
                      <th>Scenario</th>
                      <th>EVA-A</th>
                      <th>EVA-X</th>
                      <th>EVA-S</th>
                      <th>Metrics</th>
                    </tr>
                  </thead>
                  <tbody>
                    {drillRecords.map((r) => (
                      <DrillRow key={r.trial_id} record={r} />
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          )}

          <div className="card">
            <p className="eyebrow">Config A/B</p>
            <AbCompare cells={results.data.cells} dim={dim} />
          </div>

          <div className="card">
            <p className="eyebrow">Perturbation Δ vs clean</p>
            {deltas.isLoading && <p className="muted small">Running permutation tests…</p>}
            {deltas.isError && (
              <p className="muted small">
                No delta grid — this run may have no perturbed conditions.
              </p>
            )}
            {deltas.data && Object.keys(deltas.data.cells).length > 0 ? (
              <DeltaHeatmap
                deltas={deltas.data}
                dim={dim}
                dark={dark}
                onSelectCell={(config, condition) => setDrillCell({ config, condition })}
              />
            ) : (
              deltas.data && <p className="muted small">No perturbed conditions in this run.</p>
            )}
          </div>

          <div className="card">
            <p className="eyebrow">Diagnostic signals</p>
            {runId && perTrial.data ? (
              <DiagnosticsPanel runId={runId} records={perTrial.data.per_trial} />
            ) : (
              <p className="small muted">
                {perTrial.isError
                  ? 'Could not load per-trial records, so no diagnostics are available.'
                  : 'Diagnostics (latency distributions, entity accuracy by type) aggregate from per-trial scores where present — loading…'}
              </p>
            )}
          </div>
        </>
      )}
    </div>
  )
}
