import { useEffect, useMemo, useRef, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { useGenerationJobs, useReviewScenario, useScenarios } from '../api/hooks'
import type { DecisionNode, GenerationJobStatus, IntentType, ScenarioEnvelope } from '../api/types'

function DecisionTree({ nodes }: { nodes: DecisionNode[] }) {
  if (!nodes.length) return <p className="small muted">No decision tree.</p>
  return (
    <ul className="tree">
      {nodes.map((n) => (
        <li key={n.node_id}>
          <span className="small">
            <strong>{n.condition}</strong> → {n.action}
          </span>
          {n.children.length > 0 && <DecisionTree nodes={n.children} />}
        </li>
      ))}
    </ul>
  )
}

/** Flat key diff between initial and ground-truth DB (display-level; the
 *  authoritative diff is the deterministic completion hash, §9.1). */
export function groundTruthDiff(
  initial: Record<string, unknown>,
  truth: Record<string, unknown>,
  prefix = '',
): { path: string; from: string; to: string }[] {
  const rows: { path: string; from: string; to: string }[] = []
  const keys = new Set([...Object.keys(initial), ...Object.keys(truth)])
  for (const key of keys) {
    const a = initial[key]
    const b = truth[key]
    const path = prefix ? `${prefix}.${key}` : key
    if (JSON.stringify(a) === JSON.stringify(b)) continue
    const bothObjects =
      a !== null &&
      b !== null &&
      typeof a === 'object' &&
      typeof b === 'object' &&
      !Array.isArray(a) &&
      !Array.isArray(b)
    if (bothObjects) {
      rows.push(
        ...groundTruthDiff(a as Record<string, unknown>, b as Record<string, unknown>, path),
      )
    } else {
      rows.push({
        path,
        from: a === undefined ? '∅' : JSON.stringify(a),
        to: b === undefined ? '∅' : JSON.stringify(b),
      })
    }
  }
  return rows
}

/** Reviewer-facing labels for the raw review-status enum. */
export const STATUS_META: Record<string, { label: string; chip: string; dot: string }> = {
  pending: { label: 'Awaiting review', chip: 'Needs review', dot: 'var(--warning)' },
  approved: { label: 'Approved for runs', chip: 'Approved for runs', dot: 'var(--good)' },
  rejected: { label: 'Discarded', chip: 'Discarded', dot: 'var(--ink-muted)' },
  needs_edit: { label: 'Needs edits', chip: 'Needs edits', dot: 'var(--serious)' },
}

const INTENT_META: Record<IntentType, string> = {
  single: 'One request',
  multi: 'Multi-step',
  adversarial: 'Tricky caller',
}

function StatusBadge({ status }: { status: string }) {
  const meta = STATUS_META[status]
  if (!meta) return <span className="badge">{status}</span>
  return (
    <span className="badge">
      <span className="dot" style={{ background: meta.dot }} />
      {meta.label}
    </span>
  )
}

/** Feasibility check: was this call completable in a dry run with a strong model? */
function FeasibilityBadge({ env }: { env: ScenarioEnvelope }) {
  const st = env.scenario.review.stress_test
  if (!st) {
    return (
      <span className="badge">
        <span className="dot" style={{ background: 'var(--baseline)' }} />
        Feasibility check running — we dry-run this call with a strong model first
      </span>
    )
  }
  return (
    <span className="badge" title={`Dry-run model: ${st.model}${st.notes ? ` — ${st.notes}` : ''}`}>
      <span className="dot" style={{ background: st.passed ? 'var(--good)' : 'var(--critical)' }} />
      {st.passed
        ? 'Verified solvable — a top model completed this call in a dry run'
        : "Failed the dry run — even a top model couldn't complete it; consider discarding"}
    </span>
  )
}

function ScenarioCard({ env }: { env: ScenarioEnvelope }) {
  const review = useReviewScenario()
  const [confirmation, setConfirmation] = useState<string | null>(null)
  const s = env.scenario
  const diff = useMemo(() => groundTruthDiff(s.initial_db, s.ground_truth_db), [s])
  const decide = (action: 'approve' | 'discard') =>
    review.mutate(
      { scenarioId: s.scenario_id, body: { action, reviewer: 'web-ui' } },
      {
        onSuccess: () =>
          setConfirmation(
            action === 'approve'
              ? 'Approved — this scenario can now be added to runs.'
              : 'Discarded — kept for reference, never run.',
          ),
      },
    )
  return (
    <article className="card stack" style={{ gap: 10 }}>
      <div className="row">
        <StatusBadge status={env.status} />
        <span className="badge">{INTENT_META[s.intent_type] ?? s.intent_type}</span>
      </div>
      <div>
        <p style={{ margin: 0, fontWeight: 600 }}>{s.user_goal}</p>
        <span className="mono small muted">{s.scenario_id}</span>
      </div>
      <div className="row small muted">
        <span>persona: {s.persona_id}</span>
        <span>domain: {s.domain}</span>
      </div>
      <div className="row">
        <FeasibilityBadge env={env} />
      </div>

      <details className="section">
        <summary>Call flow — what the caller will do</summary>
        <DecisionTree nodes={s.decision_tree} />
      </details>

      <details className="section">
        <summary>Details the caller must say (IDs, numbers)</summary>
        <table className="data">
          <thead>
            <tr>
              <th>Type</th>
              <th>Value</th>
              <th>Spoken style</th>
            </tr>
          </thead>
          <tbody>
            {s.entities.map((e, i) => (
              <tr key={i}>
                <td>{e.type}</td>
                <td className="mono">{e.value}</td>
                <td className="muted">{e.spoken_style ?? '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>

      <details className="section">
        <summary>Starting data (before the call)</summary>
        <pre className="code" style={{ maxHeight: 220 }}>
          {JSON.stringify(s.initial_db, null, 2)}
        </pre>
      </details>

      <details className="section">
        <summary>
          Definition of done — what must change ({diff.length} change{diff.length === 1 ? '' : 's'})
        </summary>
        <table className="data">
          <thead>
            <tr>
              <th>Path</th>
              <th>Initial</th>
              <th>Expected final</th>
            </tr>
          </thead>
          <tbody>
            {diff.map((d) => (
              <tr key={d.path}>
                <td className="mono">{d.path}</td>
                <td className="mono muted">{d.from}</td>
                <td className="mono">{d.to}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="small muted">
          Expected tool calls:{' '}
          {s.expected_tool_calls.map((t) => t.name).join(', ') || 'none declared'}
        </p>
      </details>

      <div className="row">
        <button
          type="button"
          className="btn primary"
          disabled={review.isPending || env.status === 'approved'}
          onClick={() => decide('approve')}
        >
          Approve for runs
        </button>
        <button
          type="button"
          className="btn danger"
          disabled={review.isPending || env.status === 'rejected'}
          onClick={() => decide('discard')}
        >
          Discard
        </button>
        {review.isError && <span className="small field-error">Review failed — retry.</span>}
        {confirmation && !review.isError && (
          <span className="small" role="status" style={{ color: 'var(--good-text)' }}>
            {confirmation}
          </span>
        )}
      </div>
      <p className="small muted" style={{ margin: 0 }}>
        Approved scenarios can be included in evaluation runs; discarded ones are kept but never
        run.
      </p>
    </article>
  )
}

// ---------------------------------------------------------------------------
// Generation-job status strip

// Show failed-job errors for jobs created within the last 24 h. We use
// created_at (not a completion timestamp) because the schema has no
// completed_at column — a job that takes >10 min and then fails would
// otherwise vanish from the banner before the user notices.
const TWENTY_FOUR_H_MS = 24 * 60 * 60_000

function relativeTime(iso: string): string {
  const ms = Date.now() - new Date(iso).getTime()
  const s = Math.round(ms / 1000)
  if (s < 60) return 'just now'
  const m = Math.round(s / 60)
  return m === 1 ? '1 min ago' : `${m} mins ago`
}

function GenerationJobsStrip({
  jobs,
  dismissedIds,
  onDismiss,
}: {
  jobs: GenerationJobStatus[]
  dismissedIds: Set<string>
  onDismiss: (id: string) => void
}) {
  const active = jobs.filter((j) => j.status === 'pending' || j.status === 'running')
  const failed = jobs.filter(
    (j) =>
      j.status === 'failed' &&
      Date.now() - new Date(j.created_at).getTime() < TWENTY_FOUR_H_MS &&
      !dismissedIds.has(j.job_id),
  )
  // Done but with discards — surface the partial-pool summary so users can see which
  // slots were lost and why, without leaving the studio to revisit the wizard.
  const partial = jobs.filter(
    (j) =>
      j.status === 'done' &&
      j.counts?.discard_reasons &&
      j.counts.discard_reasons.length > 0 &&
      Date.now() - new Date(j.created_at).getTime() < TWENTY_FOUR_H_MS &&
      !dismissedIds.has(j.job_id),
  )

  if (active.length === 0 && failed.length === 0 && partial.length === 0) return null

  return (
    <div role="status" aria-label="Generation jobs" className="stack" style={{ gap: 6 }}>
      {active.map((j) => (
        <div
          key={j.job_id}
          className="card row"
          style={{ gap: 8, padding: '8px 12px', alignItems: 'center' }}
        >
          <span
            aria-hidden="true"
            style={{
              width: 10,
              height: 10,
              borderRadius: '50%',
              background: 'var(--baseline)',
              flexShrink: 0,
              animation: 'pulse 1.4s ease-in-out infinite',
            }}
          />
          <span className="small">
            Generating scenarios — job{' '}
            <code className="mono">{j.job_id.slice(0, 8)}</code>
            {'… '}
            (started {relativeTime(j.created_at)})
          </span>
        </div>
      ))}
      {partial.map((j) => {
        const { inserted, expected, discarded, discard_reasons } = j.counts!
        return (
          <div
            key={j.job_id}
            className="card"
            style={{ padding: '8px 12px', borderColor: 'var(--warning)' }}
          >
            <div className="row" style={{ gap: 8, alignItems: 'flex-start' }}>
              <span className="small" style={{ flex: 1 }}>
                {inserted ?? '?'} of {expected ?? '?'} scenarios generated — {discarded} discarded
                {' '}(job <code className="mono">{j.job_id.slice(0, 8)}</code>)
              </span>
              <button
                type="button"
                className="btn"
                aria-label={`Dismiss partial result for job ${j.job_id.slice(0, 8)}`}
                style={{ padding: '2px 8px' }}
                onClick={() => onDismiss(j.job_id)}
              >
                ×
              </button>
            </div>
            {discard_reasons && discard_reasons.length > 0 && (
              <details style={{ marginTop: 4 }}>
                <summary className="small muted" style={{ cursor: 'pointer' }}>
                  See discard reasons
                </summary>
                <ul className="small" style={{ margin: '4px 0 0', paddingLeft: 16 }}>
                  {discard_reasons.map((d) => (
                    <li key={d.scenario_id} className="muted">
                      <strong>{d.scenario_id}</strong>: {d.reason}
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </div>
        )
      })}
      {failed.map((j) => (
        <div
          key={j.job_id}
          role="alert"
          className="card"
          style={{ padding: '8px 12px', borderColor: 'var(--critical)' }}
        >
          <div className="row" style={{ gap: 8, alignItems: 'center' }}>
            <span className="small field-error" style={{ flex: 1 }}>
              Generation failed — job <code className="mono">{j.job_id.slice(0, 8)}</code>:{' '}
              {j.error ?? 'unknown error'}
            </span>
            <button
              type="button"
              className="btn"
              aria-label={`Dismiss error for job ${j.job_id.slice(0, 8)}`}
              style={{ padding: '2px 8px' }}
              onClick={() => onDismiss(j.job_id)}
            >
              ×
            </button>
          </div>
          {j.counts?.discard_reasons && j.counts.discard_reasons.length > 0 && (
            <details style={{ marginTop: 4 }}>
              <summary className="small muted" style={{ cursor: 'pointer' }}>
                See discard reasons
              </summary>
              <ul className="small" style={{ margin: '4px 0 0', paddingLeft: 16 }}>
                {j.counts.discard_reasons.map((d) => (
                  <li key={d.scenario_id} className="muted">
                    <strong>{d.scenario_id}</strong>: {d.reason}
                  </li>
                ))}
              </ul>
            </details>
          )}
        </div>
      ))}
    </div>
  )
}

// ---------------------------------------------------------------------------

const STATUS_FILTERS = ['all', 'pending', 'approved', 'rejected', 'needs_edit'] as const
const INTENT_FILTERS = ['all', 'single', 'multi', 'adversarial'] as const

const DISMISSED_STORAGE_KEY = 'gemini-live-eval:dismissed-job-alerts'

function loadDismissedIds(): Set<string> {
  try {
    const raw = sessionStorage.getItem(DISMISSED_STORAGE_KEY)
    if (raw) {
      const parsed = JSON.parse(raw)
      if (Array.isArray(parsed)) return new Set(parsed)
    }
  } catch {
    // Ignore storage errors in test or SSR environments
  }
  return new Set()
}

function saveDismissedIds(ids: Set<string>): void {
  try {
    sessionStorage.setItem(DISMISSED_STORAGE_KEY, JSON.stringify([...ids]))
  } catch {
    // Ignore storage errors
  }
}

export function ScenarioStudio({ _pollMs }: { _pollMs?: number } = {}) {
  // null = automatic: start on "Needs review", fall back to "All" when empty.
  const [statusChoice, setStatusChoice] = useState<(typeof STATUS_FILTERS)[number] | null>(null)
  const [intent, setIntent] = useState<(typeof INTENT_FILTERS)[number]>('all')
  // One unfiltered fetch; all filtering happens client-side.
  const scenarios = useScenarios()

  // Generation-job observability ------------------------------------------------
  const qc = useQueryClient()
  const jobs = useGenerationJobs(20, _pollMs)
  const [dismissedIds, setDismissedIds] = useState<Set<string>>(() => loadDismissedIds())
  const prevJobsRef = useRef<GenerationJobStatus[]>([])

  const handleDismiss = (id: string) => {
    setDismissedIds((prev) => {
      const next = new Set([...prev, id])
      saveDismissedIds(next)
      return next
    })
  }

  useEffect(() => {
    const prev = prevJobsRef.current
    const curr = jobs.data ?? []
    // When any job transitions from pending/running → done, invalidate the
    // scenarios list so newly generated cards appear without a manual reload.
    const justSucceeded = curr.some(
      (j) =>
        j.status === 'done' &&
        prev.some(
          (p) => p.job_id === j.job_id && (p.status === 'pending' || p.status === 'running'),
        ),
    )
    if (justSucceeded) {
      void qc.invalidateQueries({ queryKey: ['scenarios'] })
    }
    prevJobsRef.current = curr
  }, [jobs.data, qc])

  const all = scenarios.data ?? []
  const countFor = (f: (typeof STATUS_FILTERS)[number]) =>
    f === 'all' ? all.length : all.filter((e) => e.status === f).length
  const status = statusChoice ?? (countFor('pending') > 0 ? 'pending' : 'all')

  const visible = all.filter(
    (e) =>
      (status === 'all' || e.status === status) &&
      (intent === 'all' || e.scenario.intent_type === intent),
  )

  return (
    <div className="stack">
      {jobs.data && (
        <GenerationJobsStrip
          jobs={jobs.data}
          dismissedIds={dismissedIds}
          onDismiss={handleDismiss}
        />
      )}

      <header>
        <p className="eyebrow">Step 2 · Generated scenarios, human-reviewed</p>
        <h1 className="page-title">Scenario studio</h1>
        <p className="page-lede">
          Every card is one generated scenario: the caller's goal, the decisions they'll make, the
          entities they must convey, and the database state that defines "done". Approve what runs;
          discard what doesn't.
        </p>
      </header>

      <div className="filter-chips" role="group" aria-label="Review status">
        {STATUS_FILTERS.map((f) => (
          <button
            key={f}
            type="button"
            aria-current={status === f ? 'true' : undefined}
            onClick={() => setStatusChoice(f)}
          >
            {f === 'all' ? 'All' : (STATUS_META[f]?.chip ?? f)} ({countFor(f)})
          </button>
        ))}
      </div>
      <div className="filter-chips" role="group" aria-label="Caller intent">
        {INTENT_FILTERS.map((f) => (
          <button
            key={f}
            type="button"
            aria-current={intent === f ? 'true' : undefined}
            onClick={() => setIntent(f)}
          >
            {f === 'all' ? 'All intents' : INTENT_META[f]}
          </button>
        ))}
        <span className="small muted">
          {visible.length} scenario{visible.length === 1 ? '' : 's'} shown
        </span>
      </div>

      {scenarios.isLoading && <p className="muted">Loading scenarios…</p>}
      {scenarios.isError && (
        <div className="card">
          Could not load scenarios from the API. Check that the service is running, then reload.
        </div>
      )}
      {scenarios.data && visible.length === 0 && (
        <div className="card">
          No scenarios match these filters. Generate scenarios from an onboarding contract to
          populate the studio.
        </div>
      )}

      <div className="scenario-grid">
        {visible.map((env) => (
          <ScenarioCard key={env.scenario.scenario_id} env={env} />
        ))}
      </div>
    </div>
  )
}
