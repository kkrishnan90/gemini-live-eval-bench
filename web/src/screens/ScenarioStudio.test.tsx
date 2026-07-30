import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { setupServer } from 'msw/node'
import { afterAll, afterEach, beforeAll, describe, expect, it } from 'vitest'
import type { Scenario, ScenarioEnvelope } from '../api/types'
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

function renderStudio() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={qc}>
      <ScenarioStudio />
    </QueryClientProvider>,
  )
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
