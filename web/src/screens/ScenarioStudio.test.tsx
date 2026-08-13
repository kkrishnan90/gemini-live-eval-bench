import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { setupServer } from 'msw/node'
import { afterAll, afterEach, beforeAll, describe, expect, it } from 'vitest'
import type { GenerationJobStatus, Scenario, ScenarioEnvelope } from '../api/types'
import { ScenarioStudio } from './ScenarioStudio'

function makeScenario(overrides: Partial<Scenario>): Scenario {
  return {
    scenario_id: 'scn-000',
    domain: 'food-delivery',
    intent_type: 'single',
    user_goal: 'Get a refund for a cold order',
    decision_tree: [],
    persona_id: 'persona-1',
    entities: [],
    initial_db: { order: { status: 'delivered' } },
    ground_truth_db: { order: { status: 'refunded' } },
    expected_tool_calls: [],
    auth_requirements: {},
    review: { status: 'pending' },
    ...overrides,
  }
}

const envelopes: ScenarioEnvelope[] = [
  {
    status: 'pending',
    updated_at: '2026-07-14T00:00:00Z',
    scenario: makeScenario({
      scenario_id: 'scn-001',
      intent_type: 'single',
      user_goal: 'Get a refund for a cold order',
    }),
  },
  {
    status: 'approved',
    updated_at: '2026-07-14T00:00:00Z',
    scenario: makeScenario({
      scenario_id: 'scn-002',
      intent_type: 'multi',
      user_goal: 'Change the delivery address and add a tip',
      review: {
        status: 'approved',
        stress_test: { model: 'gemini-2.5-pro', passed: true },
      },
    }),
  },
  {
    status: 'rejected',
    updated_at: '2026-07-14T00:00:00Z',
    scenario: makeScenario({
      scenario_id: 'scn-003',
      intent_type: 'adversarial',
      user_goal: 'Demand a refund for an order that was never placed',
      review: {
        status: 'rejected',
        stress_test: { model: 'gemini-2.5-pro', passed: false },
      },
    }),
  },
  {
    status: 'needs_edit',
    updated_at: '2026-07-14T00:00:00Z',
    scenario: makeScenario({
      scenario_id: 'scn-004',
      intent_type: 'single',
      user_goal: 'Cancel a subscription before renewal',
    }),
  },
]

let lastReview: { scenarioId: string; body: Record<string, unknown> } | null = null

const server = setupServer(
  http.get('/api/scenarios', () => HttpResponse.json(envelopes)),
  // Default: no in-flight generation jobs (overridden by specific tests below).
  http.get('/api/scenarios/generate', () => HttpResponse.json([])),
  http.post('/api/scenarios/:scenarioId/review', async ({ params, request }) => {
    lastReview = {
      scenarioId: String(params.scenarioId),
      body: (await request.json()) as Record<string, unknown>,
    }
    return HttpResponse.json(envelopes[0])
  }),
)

beforeAll(() => server.listen({ onUnhandledRequest: 'bypass' }))
afterEach(() => {
  server.resetHandlers()
  lastReview = null
})
afterAll(() => server.close())

function renderStudio(pollMs?: number) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return {
    qc,
    ...render(
      <QueryClientProvider client={qc}>
        <ScenarioStudio _pollMs={pollMs} />
      </QueryClientProvider>,
    ),
  }
}

describe('<ScenarioStudio /> — unified list with plain-language filter chips', () => {
  it('shows status chips with counts and defaults to Needs review', async () => {
    renderStudio()
    expect(await screen.findByRole('button', { name: 'All (4)' })).toBeInTheDocument()
    const chips = screen.getByRole('group', { name: 'Review status' })
    const needsReview = within(chips).getByRole('button', { name: 'Needs review (1)' })
    expect(within(chips).getByRole('button', { name: 'Approved for runs (1)' })).toBeInTheDocument()
    expect(within(chips).getByRole('button', { name: 'Discarded (1)' })).toBeInTheDocument()
    expect(within(chips).getByRole('button', { name: 'Needs edits (1)' })).toBeInTheDocument()

    // default selection is Needs review — only the pending card is visible
    expect(needsReview).toHaveAttribute('aria-current', 'true')
    expect(screen.getByText('Get a refund for a cold order')).toBeInTheDocument()
    expect(screen.queryByText('Change the delivery address and add a tip')).toBeNull()
  })

  it('falls back to All when nothing needs review', async () => {
    server.use(http.get('/api/scenarios', () => HttpResponse.json([envelopes[1]])))
    renderStudio()
    expect(await screen.findByRole('button', { name: 'All (1)' })).toHaveAttribute(
      'aria-current',
      'true',
    )
    expect(await screen.findByText('Change the delivery address and add a tip')).toBeInTheDocument()
  })

  it('filters client-side via chips and maps enums to plain labels', async () => {
    const user = userEvent.setup()
    renderStudio()
    await user.click(await screen.findByRole('button', { name: 'All (4)' }))
    expect(screen.getByText('4 scenarios shown')).toBeInTheDocument()

    // raw enums never leak into the badges
    expect(screen.getByText('Awaiting review')).toBeInTheDocument()
    expect(screen.getByText('Needs edits')).toBeInTheDocument()
    expect(screen.queryByText('needs_edit')).toBeNull()
    expect(screen.queryByText('rejected')).toBeNull()

    // intent enums become caller language (filter chip + card badge each)
    expect(screen.getAllByText('One request').length).toBeGreaterThanOrEqual(2)
    expect(screen.getAllByText('Multi-step').length).toBeGreaterThanOrEqual(2)
    expect(screen.getAllByText('Tricky caller').length).toBeGreaterThanOrEqual(2)

    // feasibility check copy replaces model ids + valid_ratio jargon
    expect(
      screen.getByText('Verified solvable — a top model completed this call in a dry run'),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        "Failed the dry run — even a top model couldn't complete it; consider discarding",
      ),
    ).toBeInTheDocument()
    expect(screen.queryByText(/gemini-2\.5-pro/)).toBeNull()

    // intent chip narrows further
    await user.click(screen.getByRole('button', { name: 'Tricky caller' }))
    expect(screen.getByText('1 scenario shown')).toBeInTheDocument()
    expect(
      screen.getByText('Demand a refund for an order that was never placed'),
    ).toBeInTheDocument()
  })

  it('labels actions plainly and confirms an approval inline', async () => {
    const user = userEvent.setup()
    renderStudio()
    const card = (await screen.findByText('Get a refund for a cold order')).closest('article')!
    expect(within(card).getByRole('button', { name: 'Approve for runs' })).toBeInTheDocument()
    expect(within(card).getByRole('button', { name: 'Discard' })).toBeInTheDocument()
    expect(
      within(card).getByText(
        'Approved scenarios can be included in evaluation runs; discarded ones are kept but never run.',
      ),
    ).toBeInTheDocument()

    await user.click(within(card).getByRole('button', { name: 'Approve for runs' }))
    expect(
      await within(card).findByText('Approved — this scenario can now be added to runs.'),
    ).toBeInTheDocument()
    expect(lastReview).toEqual({
      scenarioId: 'scn-001',
      body: { action: 'approve', reviewer: 'web-ui' },
    })
  })
})

describe('<ScenarioStudio /> — generation-job status strip', () => {
  const runningJob: GenerationJobStatus = {
    job_id: 'abcdef12-dead-beef-0000-000000000000',
    status: 'running',
    counts: null,
    error: null,
    created_at: new Date(Date.now() - 90_000).toISOString(), // 1.5 min ago
  }

  it('shows a pulse strip for each pending/running job', async () => {
    server.use(http.get('/api/scenarios/generate', () => HttpResponse.json([runningJob])))
    renderStudio(50)

    const strip = await screen.findByRole('status', { name: 'Generation jobs' })
    expect(strip).toHaveTextContent('Generating scenarios')
    expect(strip).toHaveTextContent('abcdef12') // first 8 chars of job_id
    expect(strip).toHaveTextContent('ago') // relative time shown
  })

  it('strip disappears and scenarios are re-fetched when job transitions to done', async () => {
    let listCall = 0
    const doneJob: GenerationJobStatus = { ...runningJob, status: 'done', counts: { generated: 3, passed_consistency: 3, discarded: 0, stress_passed: 3 } }

    let scenarioFetchCount = 0
    server.use(
      http.get('/api/scenarios', () => {
        scenarioFetchCount++
        return HttpResponse.json(envelopes)
      }),
      http.get('/api/scenarios/generate', () =>
        HttpResponse.json(listCall++ === 0 ? [runningJob] : [doneJob]),
      ),
    )

    renderStudio(30)

    // First fetch: running → strip visible
    await screen.findByRole('status', { name: 'Generation jobs' })
    const countBefore = scenarioFetchCount

    // Second poll (30 ms) flips the job to done → invalidation triggers a scenarios refetch.
    // Both the strip disappearance and the counter increment are async effects; wrap each
    // independently to avoid relying on microtask ordering between them.
    await waitFor(() => {
      expect(screen.queryByRole('status', { name: 'Generation jobs' })).toBeNull()
    })
    await waitFor(() => {
      expect(scenarioFetchCount).toBeGreaterThan(countBefore)
    })
  })

  it('shows a dismissible error for a failed job created 30 min ago (within 24 h)', async () => {
    const user = userEvent.setup()
    const failedJob: GenerationJobStatus = {
      ...runningJob,
      status: 'failed',
      error: 'pipeline exploded',
      created_at: new Date(Date.now() - 30 * 60_000).toISOString(), // 30 min ago
    }
    server.use(http.get('/api/scenarios/generate', () => HttpResponse.json([failedJob])))
    renderStudio(50)

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent('Generation failed')
    expect(alert).toHaveTextContent('pipeline exploded')

    await user.click(screen.getByRole('button', { name: /Dismiss error for job abcdef12/ }))
    expect(screen.queryByRole('alert')).toBeNull()
  })

  it('does NOT show an error row for a failed job older than 24 h', async () => {
    const oldFailedJob: GenerationJobStatus = {
      ...runningJob,
      status: 'failed',
      error: 'ancient failure',
      created_at: new Date(Date.now() - 25 * 60 * 60_000).toISOString(), // 25 h ago
    }
    server.use(http.get('/api/scenarios/generate', () => HttpResponse.json([oldFailedJob])))
    // Give the hook time to fetch; wait for scenarios to load as a proxy for
    // the component having settled, then assert the error banner is absent.
    renderStudio(50)
    await screen.findByRole('button', { name: 'All (4)' }) // scenarios loaded
    expect(screen.queryByRole('alert')).toBeNull()
    expect(screen.queryByRole('status', { name: 'Generation jobs' })).toBeNull()
  })

  it('shows a partial-completion note for a done job with discard_reasons within 24 h', async () => {
    const user = userEvent.setup()
    const partialJob: GenerationJobStatus = {
      ...runningJob,
      status: 'done',
      counts: {
        generated: 4,
        passed_consistency: 1,
        discarded: 3,
        stress_passed: 1,
        inserted: 1,
        expected: 4,
        discard_reasons: [
          { scenario_id: 'multi-0', reason: 'fewer than 2 consistency-passing single-intent scenarios' },
          { scenario_id: 'multi-1', reason: 'fewer than 2 consistency-passing single-intent scenarios' },
          { scenario_id: 'multi-2', reason: 'fewer than 2 consistency-passing single-intent scenarios' },
        ],
      },
      created_at: new Date(Date.now() - 5 * 60_000).toISOString(), // 5 min ago
    }
    server.use(http.get('/api/scenarios/generate', () => HttpResponse.json([partialJob])))
    renderStudio(50)

    const strip = await screen.findByRole('status', { name: 'Generation jobs' })
    expect(strip).toHaveTextContent('1 of 4 scenarios generated — 3 discarded')
    expect(strip).toHaveTextContent('abcdef12') // job_id prefix

    // Dismiss hides the partial note
    const dismissBtn = screen.getByRole('button', { name: /Dismiss partial result for job abcdef12/ })
    await user.click(dismissBtn)
    expect(screen.queryByRole('status', { name: 'Generation jobs' })).toBeNull()
  })

  it('does NOT show partial note for a done job without discard_reasons', async () => {
    const fullJob: GenerationJobStatus = {
      ...runningJob,
      status: 'done',
      counts: { generated: 3, passed_consistency: 3, discarded: 0, stress_passed: 3 },
      created_at: new Date(Date.now() - 5 * 60_000).toISOString(),
    }
    server.use(http.get('/api/scenarios/generate', () => HttpResponse.json([fullJob])))
    renderStudio(50)
    await screen.findByRole('button', { name: 'All (4)' }) // scenarios loaded
    // Full done job → strip is absent (no partial note needed)
    expect(screen.queryByRole('status', { name: 'Generation jobs' })).toBeNull()
  })
})
