import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { setupServer } from 'msw/node'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { afterAll, afterEach, beforeAll, describe, expect, it } from 'vitest'
import type { DeltasResponse, ResultsResponse } from '../api/types'
import { aggregateFailureSentence, ResultsScreen, trialInCell } from './Results'

/**
 * Mock /results payload built from the KNOWN aggregation fixture
 * (libs/aggregation/tests/test_agg_passrates.py): 3 scenarios × k=3 with
 * S1=[1,1,1] S2=[1,0,1] S3=[0,0,0] ⇒
 *   pass@1 = 5/9, pass@k = 2/3, pass^k = 35/81, gap = 19/81.
 */
const rates = {
  'pass@1': 5 / 9,
  'pass@k': 2 / 3,
  'pass^k': 35 / 81,
  reliability_gap: 19 / 81,
  n_scenarios: 3,
  n_trials: 9,
  k: 3,
  ragged: false,
  ci: {
    'pass@1': [0.33, 0.78] as [number, number],
    'pass@k': [0.33, 1.0] as [number, number],
    'pass^k': [0.1, 0.75] as [number, number],
  },
}

const results: ResultsResponse = {
  run_id: 'run-x',
  thresholds: { task_completion: 1.0, faithfulness: 0.5 },
  resamples: 1000,
  seed: 0,
  cells: [{ agent_config_id: 'baseline-v1', condition: 'clean', eva_a: rates, eva_x: null }],
}

const deltas: DeltasResponse = {
  run_id: 'run-x',
  alpha: 0.05,
  n_permutations: 10_000,
  seed: 0,
  cells: {},
}

/** Per-trial fixture served by the read-only recompute endpoint: every trial
 * fails task_completion + faithfulness, everything else passes. */
const perTrialMetrics = {
  task_completion: false,
  faithfulness: false,
  speech_fidelity: true,
  turn_taking: true,
  progression: true,
  conciseness: true,
}

const perTrial = [1, 2, 3, 4, 5].map((n) => ({
  trial_id: `run-x-baseline-v1-scn-00${n}-clean-t0`,
  scenario_id: `scn-00${n}`,
  eva_a: false,
  eva_x: true,
  metrics: { ...perTrialMetrics },
}))

const recompute = {
  run_id: 'run-x',
  thresholds: { task_completion: 1.0, faithfulness: 0.5 },
  persisted: false,
  per_trial: perTrial,
  cells: results.cells,
}

const trialDetail = (trialId: string) => ({
  trial_id: trialId,
  run_id: 'run-x',
  scenario_id: 'scn-001',
  agent_config_id: 'baseline-v1',
  perturbation_id: null,
  condition: 'clean',
  trial_index: 0,
  state: 'scored',
  rerun_count: 0,
  end_reason: 'hangup',
  resumed: false,
  artifacts: null,
  usage: null,
  gate: null,
  scores: {
    task_completion: 0,
    faithfulness: 0.2,
    rationales: {
      task_completion: 'The rider asked for a refund but the agent never called issue_refund.',
      faithfulness: 'The agent invented a delivery ETA that no tool returned.',
    },
    diagnostics: { tool_call_validity: 0.5, authentication_success: 1 },
  },
  updated_at: '2026-07-14T00:00:00Z',
})

const server = setupServer(
  http.get('/api/runs/run-x/results', () => HttpResponse.json(results)),
  http.get('/api/runs/run-x/results/deltas', () => HttpResponse.json(deltas)),
  http.post('/api/runs/run-x/recompute-thresholds', () => HttpResponse.json(recompute)),
  http.get('/api/trials/:trialId', ({ params }) =>
    HttpResponse.json(trialDetail(String(params.trialId))),
  ),
)

beforeAll(() => server.listen({ onUnhandledRequest: 'bypass' }))
afterEach(() => server.resetHandlers())
afterAll(() => server.close())

function renderResults() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={qc}>
      <MemoryRouter initialEntries={['/runs/run-x/results']}>
        <Routes>
          <Route path="/runs/:runId/results" element={<ResultsScreen />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

describe('<ResultsScreen /> — §10 table math rendering on the 35/81 fixture', () => {
  it('renders pass@1 / pass@k / pass^k and the reliability gap correctly', async () => {
    renderResults()
    // pass@1 = 5/9
    expect(await screen.findByText('55.6%')).toBeInTheDocument()
    // pass@k = 2/3
    expect(screen.getByText('66.7%')).toBeInTheDocument()
    // pass^k = 35/81
    expect(screen.getByText('43.2%')).toBeInTheDocument()
    // gap = 19/81, surfaced twice: table cell + headline callout
    expect(screen.getAllByText('23.5%').length).toBeGreaterThanOrEqual(2)
    expect(screen.getByText(/deployment-readiness number/)).toBeInTheDocument()
  })

  it('shows N × k provenance and CI whiskers with accessible labels', async () => {
    renderResults()
    expect(await screen.findByText('3 × 3')).toBeInTheDocument()
    const whiskers = screen.getAllByRole('img', { name: /95% CI/ })
    expect(whiskers.length).toBeGreaterThanOrEqual(3)
    expect(whiskers[0]).toHaveAccessibleName('95% CI 33.0% to 78.0%')
  })

  it('notes bootstrap provenance so sub-CI differences read as noise', async () => {
    renderResults()
    expect(
      await screen.findByText(/Differences smaller than CI width are noise/),
    ).toBeInTheDocument()
  })
})

describe('<ResultsScreen /> — trial report drill-down', () => {
  it('offers a View trial report button per row and opens the report with metric chips', async () => {
    const user = userEvent.setup()
    renderResults()
    const reportBtn = await screen.findByRole('button', { name: 'View trial report →' })
    await user.click(reportBtn)

    const panel = await screen.findByLabelText('Trial report')
    expect(panel).toHaveTextContent('Trial report — baseline-v1, clean (5 trials)')

    // aggregate failure sentence computed client-side from the per-trial records
    expect(panel).toHaveTextContent(
      'All 5 trials failed task_completion and faithfulness; everything else passed.',
    )

    // failing metrics render as red chips, passing collapse to a muted count
    const failChips = within(panel).getAllByRole('button', { name: '✕ task_completion' })
    expect(failChips).toHaveLength(5)
    expect(within(panel).getAllByRole('button', { name: '✕ faithfulness' })).toHaveLength(5)
    expect(within(panel).getAllByText('+4 passed')).toHaveLength(5)
  })

  it('numbers read as links with accessible drill-in labels; whisker sits outside the control', async () => {
    renderResults()
    const statLink = await screen.findByRole('button', {
      name: 'Open trials for pass@1, baseline-v1 clean',
    })
    expect(statLink).toHaveTextContent('55.6%')
    // the CI whisker is information, not part of the button
    expect(statLink.querySelector('svg')).toBeNull()
  })

  it('expanding a drill row fetches /api/trials/:id and renders the failing rationale', async () => {
    const user = userEvent.setup()
    renderResults()
    await user.click(await screen.findByRole('button', { name: 'View trial report →' }))

    const panel = await screen.findByLabelText('Trial report')
    // clicking a failing chip expands the row and lazy-loads the trial detail
    await user.click(within(panel).getAllByRole('button', { name: '✕ task_completion' })[0]!)
    expect(
      await within(panel).findByText(
        'The rider asked for a refund but the agent never called issue_refund.',
      ),
    ).toBeInTheDocument()
    expect(
      within(panel).getByText('The agent invented a delivery ETA that no tool returned.'),
    ).toBeInTheDocument()
  })

  it('loads diagnostics automatically and shows all numeric diagnostic signals', async () => {
    renderResults()
    // no manual "Load" buttons anywhere on the results screen anymore
    expect(await screen.findByText('Diagnostic signals')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Load per-trial records/ })).toBeNull()
    expect(screen.queryByRole('button', { name: /Load diagnostics/ })).toBeNull()
    // non-entity diagnostics are no longer filtered out of the means table
    expect(await screen.findByText('tool_call_validity')).toBeInTheDocument()
    expect(screen.getByText('authentication_success')).toBeInTheDocument()
  })
})

describe('aggregateFailureSentence', () => {
  it('summarises universal and partial failures', () => {
    const rec = (metrics: Record<string, boolean>) => ({
      trial_id: 't',
      scenario_id: 's',
      eva_a: false,
      eva_x: false,
      metrics,
    })
    expect(
      aggregateFailureSentence([
        rec({ task_completion: false, conciseness: true }),
        rec({ task_completion: false, conciseness: true }),
      ]),
    ).toBe('All 2 trials failed task_completion; everything else passed.')
    expect(
      aggregateFailureSentence([
        rec({ task_completion: false, conciseness: false }),
        rec({ task_completion: false, conciseness: true }),
      ]),
    ).toBe('All 2 trials failed task_completion; conciseness failed in 1 of 2.')
    expect(aggregateFailureSentence([rec({ task_completion: true })])).toBe(
      'All 1 trial passed every metric.',
    )
    expect(aggregateFailureSentence([])).toBeNull()
  })
})

describe('trialInCell — trial ids link numbers to their trials (10.8)', () => {
  it('matches the orchestrator id format {run}-{config}-{scenario}-{cond}-t{n}', () => {
    const id = 'run-x-baseline-v1-scn-042-clean-t3'
    expect(trialInCell(id, 'baseline-v1', 'clean')).toBe(true)
    expect(trialInCell(id, 'baseline-v1', 'noise-cafe')).toBe(false)
    expect(trialInCell(id, 'abstracted-v2', 'clean')).toBe(false)
  })

  it('matches perturbed conditions', () => {
    const id = 'run-x-abstracted-v2-scn-001-noise-cafe-t0'
    expect(trialInCell(id, 'abstracted-v2', 'noise-cafe')).toBe(true)
    expect(trialInCell(id, 'abstracted-v2', 'clean')).toBe(false)
  })

  it('never attributes a trial to a config whose id is a suffix of the real config', () => {
    // Config ids are user-chosen: with configs "v1" AND "baseline-v1" in one
    // run, baseline-v1's trials must not leak into the v1 drill-down cell.
    const id = 'run-x-baseline-v1-scn-042-clean-t3'
    const ctx = { runId: 'run-x', scenarioId: 'scn-042' }
    expect(trialInCell(id, 'baseline-v1', 'clean', ctx)).toBe(true)
    expect(trialInCell(id, 'v1', 'clean', ctx)).toBe(false)
  })

  it('never attributes a trial to a config that also appears inside the run id', () => {
    // run "demo-cfgA-smoke" with configs cfgA and cfgB: cfgB's trial contains
    // "-cfgA-" via the run id, but belongs to cfgB only.
    const id = 'demo-cfgA-smoke-cfgB-s1-clean-t0'
    const ctx = { runId: 'demo-cfgA-smoke', scenarioId: 's1' }
    expect(trialInCell(id, 'cfgB', 'clean', ctx)).toBe(true)
    expect(trialInCell(id, 'cfgA', 'clean', ctx)).toBe(false)
  })
})

describe('<ResultsScreen /> — model badge (Task 9)', () => {
  it('shows a model badge in the drill panel when agent-configs endpoint returns a model', async () => {
    const user = userEvent.setup()
    // Serve the agent-configs listing with an explicit model for baseline-v1
    server.use(
      http.get('/api/agent-configs', () =>
        HttpResponse.json([
          {
            config: {
              config_id: 'baseline-v1',
              system_instruction: 'Hi.',
              voice: 'Kore',
              language: 'en-US',
              model: 'gemini-3.5-flash-live-preview',
              tools: [],
            },
            updated_at: '2026-07-14T00:00:00Z',
          },
        ]),
      ),
    )
    renderResults()
    await user.click(await screen.findByRole('button', { name: 'View trial report →' }))
    const panel = await screen.findByLabelText('Trial report')
    // The badge should appear with aria-label so assistive tech reads it
    expect(within(panel).getByLabelText('model: gemini-3.5-flash-live-preview')).toBeInTheDocument()
  })
})
