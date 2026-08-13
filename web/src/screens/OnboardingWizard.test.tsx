import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { setupServer } from 'msw/node'
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest'
import type { GenerationJobStatus } from '../api/types'
import { LIVE_MODEL_IDS, DEFAULT_LIVE_MODEL } from '../api/types'
import {
  buildContract,
  OnboardingWizard,
  sampleWizardState,
  validateStep,
  type WizardState,
} from './OnboardingWizard'

/** Wraps the wizard in a QueryClientProvider (required by useGenerationJobs). */
function renderWizard(props: { pollIntervalMs?: number } = {}) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={qc}>
      <OnboardingWizard {...props} />
    </QueryClientProvider>,
  )
}

const base: WizardState = {
  name: 'Zomato rider support',
  overview: 'Riders report closed restaurants, request helper riders, and check order earnings.',
  resolutionDefinition: 'The rider issue is resolved or escalated to a fleet coach.',
  policies: 'Verify the rider before account-specific actions\n',
  configs: [
    {
      config_id: 'zomato-rider-v1',
      system_instruction: 'You are a Zomato rider-support agent.',
      voice: 'Kore',
      language: 'en-US',
      model: DEFAULT_LIVE_MODEL,
    },
  ],
  tools: [
    {
      name: 'request_helper_rider',
      description: 'Requests a helper for an eligible bulk order.',
      parametersJson: '{"type":"object","properties":{}}',
    },
  ],
  entityTypes: [
    { name: 'order_id', pattern: 'ZO-[0-9]{4}[A-Z]{2}', spoken_style: 'character-by-character' },
  ],
  thresholds: {
    task_completion: 1.0,
    faithfulness: 0.5,
    speech_fidelity: 0.95,
    turn_taking: 0.8,
    progression: 0.5,
    conciseness: 0.5,
  },
}

describe('validateStep — per-step wizard validation', () => {
  it('accepts the complete fixture on every step', () => {
    for (const step of ['use-case', 'configs', 'tools', 'entities', 'thresholds'] as const) {
      expect(validateStep(step, base)).toEqual([])
    }
  })

  it('requires a name and a real overview', () => {
    const errors = validateStep('use-case', { ...base, name: '', overview: 'too short' })
    expect(errors).toHaveLength(2)
    expect(errors[0]).toMatch(/name is required/)
  })

  it('rejects duplicate config ids and empty instructions', () => {
    const errors = validateStep('configs', {
      ...base,
      configs: [
        { config_id: 'a', system_instruction: 'x', voice: 'Kore', language: 'en-US', model: 'gemini-live-2.5-flash-native-audio' as const },
        { config_id: 'a', system_instruction: '', voice: 'Kore', language: 'en-US', model: 'gemini-live-2.5-flash-native-audio' as const },
      ],
    })
    expect(errors.some((e) => e.includes('unique'))).toBe(true)
    expect(errors.some((e) => e.includes('system instruction is required'))).toBe(true)
  })

  it('rejects invalid tool parameter JSON and non-identifier names', () => {
    const errors = validateStep('tools', {
      ...base,
      tools: [{ name: 'bad name!', description: 'd', parametersJson: '{oops' }],
    })
    expect(errors.some((e) => e.includes('identifier-like'))).toBe(true)
    expect(errors.some((e) => e.includes('not valid JSON'))).toBe(true)
  })

  it('rejects invalid entity regexes and out-of-range thresholds', () => {
    expect(
      validateStep('entities', { ...base, entityTypes: [{ name: 'code', pattern: '[' }] }),
    ).toHaveLength(1)
    expect(
      validateStep('thresholds', {
        ...base,
        thresholds: { ...base.thresholds, faithfulness: 1.5 },
      }),
    ).toHaveLength(1)
  })
})

describe('buildContract — §4.3 input contract output', () => {
  it('produces the documented shape with tools attached to every config', () => {
    const contract = buildContract(base)
    expect(contract.use_case.name).toBe('Zomato rider support')
    expect(contract.use_case.policies).toEqual(['Verify the rider before account-specific actions'])
    expect(contract.use_case.entity_types[0]?.pattern).toBe('ZO-[0-9]{4}[A-Z]{2}')
    expect(contract.agent_configs).toHaveLength(1)
    expect(contract.agent_configs[0]?.config_id).toBe('zomato-rider-v1')
    expect(contract.agent_configs[0]?.tools[0]).toEqual({
      name: 'request_helper_rider',
      description: 'Requests a helper for an eligible bulk order.',
      parameters: { type: 'object', properties: {} },
    })
  })

  it('drops unnamed tool rows and blank policy lines', () => {
    const contract = buildContract({
      ...base,
      policies: '\n  \nOnly policy\n',
      tools: [...base.tools, { name: '  ', description: '', parametersJson: '{}' }],
    })
    expect(contract.use_case.policies).toEqual(['Only policy'])
    expect(contract.agent_configs[0]?.tools).toHaveLength(1)
  })
})

describe('<OnboardingWizard /> — step gating, lint panel, contract preview', () => {
  it('blocks Continue with validation errors', async () => {
    const user = userEvent.setup()
    renderWizard()
    await user.click(screen.getByRole('button', { name: 'Continue' }))
    expect(screen.getByRole('alert')).toHaveTextContent('Use case name is required.')
  })

  it('lints tool names as you type, advisory-labelled', async () => {
    const user = userEvent.setup()
    renderWizard()
    await user.click(screen.getByRole('button', { name: /3 · Tools/ }))
    await user.type(screen.getByPlaceholderText('request_helper_rider'), 'take_photo')
    const panel = screen.getByLabelText('Tool-name lint')
    expect(panel).toHaveTextContent('take_photo')
    expect(panel).toHaveTextContent('WARN')
    expect(panel).toHaveTextContent('hardware_directive')
    expect(panel).toHaveTextContent(/advisory/i)
  })

  it('renders the contract JSON on the final step', async () => {
    const user = userEvent.setup()
    renderWizard()
    await user.type(screen.getByPlaceholderText('Zomato rider support'), 'Telco support line')
    await user.click(screen.getByRole('button', { name: /6 · Contract/ }))
    const pre = screen.getByLabelText('Input contract JSON')
    const contract = JSON.parse(pre.textContent ?? '{}') as {
      use_case: { name: string }
      agent_configs: unknown[]
    }
    expect(contract.use_case.name).toBe('Telco support line')
    expect(contract.agent_configs).toHaveLength(1)
    expect(screen.getByRole('button', { name: 'Generate scenarios' })).toBeEnabled()
    expect(screen.getByLabelText('Single-intent scenarios')).toHaveValue(3)
    expect(screen.getByLabelText('Multi-intent scenarios')).toHaveValue(0)
    expect(screen.getByLabelText('Adversarial scenarios')).toHaveValue(0)
  })
})

describe('<OnboardingWizard /> — Zomato rider sample prefill', () => {
  const EXPECTED_TOOLS = [
    'verify_rider',
    'get_active_order',
    'verify_restaurant_status',
    'release_from_order',
    'request_helper_rider',
    'get_rider_earnings',
    'get_incentive_status',
    'escalate_to_fleet_coach',
  ]

  afterEach(() => vi.restoreAllMocks())

  it('sampleWizardState passes every wizard validation step', () => {
    const s = sampleWizardState()
    for (const step of ['use-case', 'configs', 'tools', 'entities', 'thresholds'] as const) {
      expect(validateStep(step, s)).toEqual([])
    }
  })

  it('loads without confirmation on a pristine wizard and fills every step', async () => {
    const confirm = vi.spyOn(window, 'confirm')
    const user = userEvent.setup()
    renderWizard()

    await user.click(screen.getByRole('button', { name: /Load sample: Zomato rider support/ }))
    expect(confirm).not.toHaveBeenCalled()
    expect(screen.getByRole('status')).toHaveTextContent('Sample loaded — review each step')

    // step 1: use case
    expect(screen.getByPlaceholderText('Zomato rider support')).toHaveValue(
      'Zomato rider support (hi-IN)',
    )
    expect(screen.getByText(/Overview/).parentElement).toHaveTextContent(
      /Voice assistant for Zomato delivery partners \(riders\) on active duty/,
    )

    // step 5: thresholds carry the §6 speech-fidelity override
    await user.click(screen.getByRole('button', { name: /5 · Thresholds/ }))
    expect(screen.getByLabelText('Threshold for speech_fidelity')).toHaveValue(0.97)
    expect(screen.getByLabelText('Threshold for task_completion')).toHaveValue(1)

    // step 6: contract JSON is complete — hi-IN config with all 8 tools
    await user.click(screen.getByRole('button', { name: /6 · Contract/ }))
    const contract = JSON.parse(
      screen.getByLabelText('Input contract JSON').textContent ?? '{}',
    ) as {
      use_case: { entity_types: unknown[] }
      agent_configs: ((typeof base.configs)[0] & { tools: { name: string }[] })[]
    }
    expect(contract.agent_configs).toHaveLength(1)
    expect(contract.agent_configs[0]?.config_id).toBe('zomato-rider-hi-v1')
    expect(contract.agent_configs[0]?.language).toBe('hi-IN')
    expect(contract.agent_configs[0]?.system_instruction).toContain('UNMISTAKABLY IN HINDI')
    expect(contract.agent_configs[0]?.tools.map((t) => t.name)).toEqual(EXPECTED_TOOLS)
    expect(contract.use_case.entity_types).toHaveLength(4)

    // recommended generation counts and an enabled kickoff button
    expect(screen.getByLabelText('Single-intent scenarios')).toHaveValue(3)
    expect(screen.getByLabelText('Multi-intent scenarios')).toHaveValue(1)
    expect(screen.getByLabelText('Adversarial scenarios')).toHaveValue(1)
    expect(screen.getByRole('button', { name: 'Generate scenarios' })).toBeEnabled()
  })

  it('asks before overwriting user input, and respects cancel', async () => {
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(false)
    const user = userEvent.setup()
    renderWizard()
    const nameInput = screen.getByPlaceholderText('Zomato rider support')
    await user.type(nameInput, 'My own use case')

    const loadBtn = screen.getByRole('button', { name: /Load sample: Zomato rider support/ })
    await user.click(loadBtn)
    expect(confirm).toHaveBeenCalledOnce()
    expect(nameInput).toHaveValue('My own use case') // cancel keeps user input
    expect(screen.queryByRole('status')).not.toBeInTheDocument()

    confirm.mockReturnValue(true)
    await user.click(loadBtn)
    expect(nameInput).toHaveValue('Zomato rider support (hi-IN)') // accept overwrites
    expect(screen.getByRole('status')).toHaveTextContent('Sample loaded')
  })

  it('renders the lint panel as advisory-only for the sample tool names', async () => {
    const user = userEvent.setup()
    renderWizard()
    await user.click(screen.getByRole('button', { name: /Load sample: Zomato rider support/ }))
    await user.click(screen.getByRole('button', { name: /3 · Tools/ }))

    for (const name of EXPECTED_TOOLS) expect(screen.getByDisplayValue(name)).toBeInTheDocument()

    const panel = screen.getByLabelText('Tool-name lint')
    expect(panel).toHaveTextContent(/advisory/i)
    // §4 names were chosen to satisfy the lint mirror: nothing blocks, no warnings
    expect(panel).not.toHaveTextContent('WARN')
    expect(panel).toHaveTextContent('No findings')
  })
})

describe('<OnboardingWizard /> — live-model toggle (Task 9)', () => {
  it('renders a model selector with exactly three options for each config', async () => {
    const user = userEvent.setup()
    renderWizard()
    await user.click(screen.getByRole('button', { name: /2 · System instructions/ }))
    const selector = screen.getByLabelText('Live model for config 1')
    const options = Array.from(selector.querySelectorAll('option'))
    expect(options).toHaveLength(3)
    expect(options.map((o) => o.value)).toEqual(LIVE_MODEL_IDS)
    // Default is the native-audio model
    expect(selector).toHaveValue(DEFAULT_LIVE_MODEL)
  })

  it('selected model lands in the contract payload', async () => {
    const user = userEvent.setup()
    renderWizard()
    await user.click(screen.getByRole('button', { name: /2 · System instructions/ }))
    const selector = screen.getByLabelText('Live model for config 1')
    await user.selectOptions(selector, 'gemini-3.5-flash-live-preview')
    // Navigate to contract step to read the JSON
    await user.click(screen.getByRole('button', { name: /6 · Contract/ }))
    const contract = JSON.parse(
      screen.getByLabelText('Input contract JSON').textContent ?? '{}',
    ) as { agent_configs: { model?: string }[] }
    expect(contract.agent_configs[0]?.model).toBe('gemini-3.5-flash-live-preview')
  })

  it('buildContract includes model for every config', () => {
    const contract = buildContract(base)
    expect(contract.agent_configs[0]?.model).toBe(DEFAULT_LIVE_MODEL)

    const preview = buildContract({
      ...base,
      configs: [{ ...base.configs[0]!, model: 'gemini-3.5-flash-lite-live-preview' }],
    })
    expect(preview.agent_configs[0]?.model).toBe('gemini-3.5-flash-lite-live-preview')
  })
})

describe('<OnboardingWizard /> — scenario-generation kickoff + polling', () => {
  const doneCounts = { generated: 4, passed_consistency: 3, discarded: 1, stress_passed: 2 }

  /** Stateful GET handler: `statuses` served in order, last one repeats. */
  function jobHandlers(
    jobId: string,
    statuses: Array<Partial<GenerationJobStatus> & { status: GenerationJobStatus['status'] }>,
    kickoff: { triggered: boolean } = { triggered: true },
  ) {
    let call = 0
    return [
      http.post('/api/scenarios/generate', async ({ request }) => {
        lastKickoffBody = (await request.json()) as Record<string, unknown>
        return HttpResponse.json({ job_id: jobId, triggered: kickoff.triggered }, { status: 202 })
      }),
      http.get(`/api/scenarios/generate/${jobId}`, () => {
        const s = statuses[Math.min(call++, statuses.length - 1)]
        return HttpResponse.json({
          job_id: jobId,
          counts: null,
          error: null,
          created_at: '2026-07-14T00:00:00Z',
          ...s,
        })
      }),
    ]
  }

  let lastKickoffBody: Record<string, unknown> | null = null
  // Default list handler returns empty so recovery doesn't fire in kickoff tests.
  const server = setupServer(
    http.get('/api/scenarios/generate', () => HttpResponse.json([])),
  )

  beforeAll(() => server.listen({ onUnhandledRequest: 'bypass' }))
  afterEach(() => {
    server.resetHandlers()
    lastKickoffBody = null
  })
  afterAll(() => server.close())

  async function kickOff() {
    const user = userEvent.setup()
    renderWizard({ pollIntervalMs: 20 })
    await user.click(screen.getByRole('button', { name: /6 · Contract/ }))
    await user.click(screen.getByRole('button', { name: 'Generate scenarios' }))
    return user
  }

  it('POSTs the contract + counts, polls, and links to the studio on done', async () => {
    server.use(
      ...jobHandlers('job-42', [{ status: 'running' }, { status: 'done', counts: doneCounts }]),
    )
    await kickOff()

    // kickoff body carries the contract and the default counts
    await waitFor(() => expect(lastKickoffBody).not.toBeNull())
    expect(lastKickoffBody).toMatchObject({ n_single: 3, n_multi: 0, n_adversarial: 0 })
    expect(lastKickoffBody?.contract).toHaveProperty('use_case')

    const status = screen.getByRole('status', { name: 'Generation job status' })
    expect(status).toHaveTextContent('job-42')
    expect(status).toHaveTextContent('running')

    // polling advances running → done, surfaces counts + the studio CTA
    await waitFor(() => expect(status).toHaveTextContent('done'))
    expect(status).toHaveTextContent('Generated 4')
    expect(status).toHaveTextContent('passed checks 3')
    const cta = screen.getByRole('link', { name: 'Review in Scenario studio' })
    expect(cta).toHaveAttribute('href', '/scenarios')
  })

  it('surfaces the job error and stops on failed', async () => {
    server.use(
      ...jobHandlers('job-13', [
        { status: 'running' },
        { status: 'failed', error: 'mock compile error' },
      ]),
    )
    await kickOff()

    const status = screen.getByRole('status', { name: 'Generation job status' })
    await waitFor(() => expect(status).toHaveTextContent('failed'))
    expect(status).toHaveTextContent('Generation failed: mock compile error')
    // terminal state re-enables the kickoff button (retry affordance)
    expect(screen.getByRole('button', { name: 'Generate scenarios' })).toBeEnabled()
  })

  it('shows partial-pool summary with expandable discard reasons when done but incomplete', async () => {
    const partialCounts = {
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
    }
    server.use(
      ...jobHandlers('job-partial', [
        { status: 'running' },
        { status: 'done', counts: partialCounts },
      ]),
    )
    await kickOff()

    const status = screen.getByRole('status', { name: 'Generation job status' })
    await waitFor(() => expect(status).toHaveTextContent('done'))

    // Shows "N of M scenarios generated — K discarded" headline
    expect(status).toHaveTextContent('1 of 4 scenarios generated — 3 discarded')

    // Normal counts line is NOT shown (replaced by partial summary)
    expect(status).not.toHaveTextContent('Generated 4')

    // Details element with expandable reasons is present
    const details = status.querySelector('details')
    expect(details).not.toBeNull()
    expect(details).toHaveTextContent('3 slots discarded')

    // CTA still links to studio
    expect(screen.getByRole('link', { name: 'Review in Scenario studio' })).toBeInTheDocument()
  })

  it('shows the 422 validation errors when the contract is rejected', async () => {
    server.use(
      http.post('/api/scenarios/generate', () =>
        HttpResponse.json(
          { detail: { errors: ['use_case.overview: field is required'] } },
          { status: 422 },
        ),
      ),
    )
    await kickOff()

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent('Generation kickoff failed')
    expect(alert).toHaveTextContent('use_case.overview: field is required')
  })

  it('explains dev mode when the job was not triggered', async () => {
    server.use(...jobHandlers('job-dev', [{ status: 'pending' }], { triggered: false }))
    await kickOff()

    const status = screen.getByRole('status', { name: 'Generation job status' })
    expect(status).toHaveTextContent('pending')
    expect(status).toHaveTextContent(/Dev mode/i)
  })

  it('disables Generate and shows error when n_multi > 0 and n_single < 2', async () => {
    const user = userEvent.setup()
    renderWizard({ pollIntervalMs: 20 })
    await user.click(screen.getByRole('button', { name: /6 · Contract/ }))

    const singleInput = screen.getByLabelText('Single-intent scenarios')
    const multiInput = screen.getByLabelText('Multi-intent scenarios')
    const generateBtn = screen.getByRole('button', { name: 'Generate scenarios' })

    // Set single=1, multi=3 → doomed config
    await user.clear(singleInput)
    await user.type(singleInput, '1')
    await user.clear(multiInput)
    await user.type(multiInput, '3')

    // Button disabled and error message visible
    expect(generateBtn).toBeDisabled()
    expect(
      screen.getByRole('alert', { hidden: false }),
    ).toHaveTextContent('Multi-intent scenarios are composed from at least 2 single-intent scenarios')
    expect(screen.getByRole('alert')).toHaveTextContent('requested single=1')

    // Bump single to 2 → valid config, button re-enabled, error gone
    await user.clear(singleInput)
    await user.type(singleInput, '2')
    expect(generateBtn).toBeEnabled()
    expect(screen.queryByRole('alert')).toBeNull()
  })
})

describe('<OnboardingWizard /> — remount recovery from server list', () => {
  const recoveryJob: GenerationJobStatus = {
    job_id: 'recovered-00-1234-5678',
    status: 'running',
    counts: null,
    error: null,
    created_at: '2026-08-13T10:00:00Z',
  }

  const server = setupServer(
    http.get('/api/scenarios/generate', () => HttpResponse.json([recoveryJob])),
    http.get('/api/scenarios/generate/recovered-00-1234-5678', () =>
      HttpResponse.json(recoveryJob),
    ),
  )

  beforeAll(() => server.listen({ onUnhandledRequest: 'bypass' }))
  afterEach(() => server.resetHandlers())
  afterAll(() => server.close())

  it('shows the tracking card on the contract step after remount without any kickoff', async () => {
    const user = userEvent.setup()
    renderWizard({ pollIntervalMs: 50 })

    // Navigate directly to the contract step (wizard allows clicking step buttons freely).
    await user.click(await screen.findByRole('button', { name: /6 · Contract/ }))

    // Recovery fires once serverJobs.data loads — tracking card appears without any kickoff.
    const status = await screen.findByRole('status', { name: 'Generation job status' })
    expect(status).toHaveTextContent('recovered-00-1234-5678')
    expect(status).toHaveTextContent('running')

    // Generate button is disabled while a job is in flight.
    expect(screen.getByRole('button', { name: 'Generate scenarios' })).toBeDisabled()
  })

  it('does NOT show a tracking card when the server list contains only done/failed jobs', async () => {
    const terminalJob: GenerationJobStatus = {
      ...recoveryJob,
      job_id: 'finished-job-9999-0000',
      status: 'done',
      counts: { generated: 5, passed_consistency: 4, discarded: 1, stress_passed: 4 },
    }
    // Override the server handler for this test to return a done job.
    server.use(http.get('/api/scenarios/generate', () => HttpResponse.json([terminalJob])))

    const user = userEvent.setup()
    renderWizard({ pollIntervalMs: 50 })
    await user.click(await screen.findByRole('button', { name: /6 · Contract/ }))

    // Wait for the hook to fetch (Generate button being enabled means gen is idle).
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Generate scenarios' })).toBeEnabled(),
    )
    expect(screen.queryByRole('status', { name: 'Generation job status' })).toBeNull()
  })
})
