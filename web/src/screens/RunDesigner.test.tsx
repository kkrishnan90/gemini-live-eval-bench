import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'
import { VERTEX_LIVE_VOICES } from '../api/types'
import {
  freshRunId,
  normalizeSimulatorConfigForDesigner,
  RunDesigner,
  simulatorConfigForBackend,
  withInteractionMode,
} from './RunDesigner'

const mocks = vi.hoisted(() => ({ mutate: vi.fn() }))

vi.mock('../api/hooks', () => ({
  useAgentConfigs: () => ({
    isLoading: false,
    isError: false,
    data: [
      {
        config: {
          config_id: 'baseline-v1',
          system_instruction: 'Help the caller.',
          voice: 'Kore',
          language: 'en-US',
          model: 'gemini-live-2.5-flash-native-audio',
          tools: [],
        },
        updated_at: '2026-08-23T00:00:00Z',
      },
    ],
  }),
  useScenarios: () => ({
    isLoading: false,
    isError: false,
    data: [
      {
        scenario: {
          scenario_id: 'scenario-1',
          intent_type: 'single',
        },
      },
    ],
  }),
  useCreateRun: () => ({
    mutate: mocks.mutate,
    isPending: false,
    isError: false,
    error: null,
  }),
}))

describe('freshRunId', () => {
  it('embeds date+time and stays unique across calls', () => {
    const a = freshRunId()
    const b = freshRunId()
    expect(a).toMatch(/^run-\d{4}-\d{2}-\d{2}-\d{6}-[a-z0-9]{1,3}$/)
    expect(b).toMatch(/^run-\d{4}-\d{2}-\d{2}-\d{6}-[a-z0-9]{1,3}$/)
    expect(a).not.toBe(b)
  })
})

describe('caller simulator config', () => {
  it('offers all 30 documented Vertex voices and couples interaction to VAD', () => {
    expect(VERTEX_LIVE_VOICES).toHaveLength(30)
    const live = simulatorConfigForBackend('gemini_live_native')
    expect(live.feature_flags.live_native_enabled).toBe(true)
    expect(live).toMatchObject({
      interaction_mode: 'controlled',
      vad_mode: 'explicit',
      state_driver: 'function_tool',
      condition_evidence_mode: 'model_claim_experimental',
      evidence_contract_version: 'model-claim-v1',
      simulator_release: 'vertex-live-native-v1',
      feature_flags: {
        live_native_enabled: true,
        transactional_prefetch_enabled: false,
      },
    })
    expect(withInteractionMode(live, 'naturalistic').vad_mode).toBe('automatic')
  })

  it('normalizes stale drafts and resets both backend directions from exact defaults', () => {
    const staleLive = {
      ...simulatorConfigForBackend('gemini_live_native'),
      state_driver: 'harness_context' as const,
      condition_evidence_mode: 'harness_evidence' as const,
      evidence_contract_version: 'harness-evidence-v1',
      simulator_release: 'vertex-live-native-v4-prefetched-transactional',
      feature_flags: {
        ...simulatorConfigForBackend('gemini_live_native').feature_flags,
        transactional_prefetch_enabled: true,
      },
    }
    expect(normalizeSimulatorConfigForDesigner(staleLive)).toEqual(
      simulatorConfigForBackend('gemini_live_native'),
    )
    expect(normalizeSimulatorConfigForDesigner({ ...staleLive, backend: 'gemini_tts' })).toEqual(
      simulatorConfigForBackend('gemini_tts'),
    )
    expect(
      normalizeSimulatorConfigForDesigner({
        ...simulatorConfigForBackend('gemini_tts'),
        backend: 'gemini_live_native',
      }),
    ).toEqual(simulatorConfigForBackend('gemini_live_native'))
  })

  it('renders controls and snapshots the selected Live-native config in create payload', async () => {
    mocks.mutate.mockReset()
    const user = userEvent.setup()
    render(
      <MemoryRouter>
        <RunDesigner />
      </MemoryRouter>,
    )

    expect(screen.getByLabelText('Caller simulator')).toHaveTextContent(
      'Selected noise, telephony, and barge-in perturbations',
    )
    expect(screen.getByLabelText('Caller voice').querySelectorAll('option')).toHaveLength(30)

    await user.selectOptions(screen.getByLabelText('Simulator backend'), 'gemini_live_native')
    const instrument = screen.getByLabelText('Simulator instrument status')
    expect(instrument).toHaveTextContent('Experimental Live-native candidate')
    expect(instrument).toHaveTextContent('zero release authority')
    expect(instrument).toHaveTextContent('model_claim_experimental')
    expect(instrument).toHaveTextContent('model-claim-v1')
    expect(instrument).toHaveTextContent('deterministic-speech-v1')
    expect(instrument).toHaveTextContent('hi-en-core-v1')
    expect(instrument).toHaveTextContent('transactional prefetch Off')
    expect(screen.queryByLabelText('Simulator state driver')).not.toBeInTheDocument()
    await user.selectOptions(screen.getByLabelText('Caller voice'), 'Aoede')
    await user.clear(screen.getByLabelText('Caller language'))
    await user.type(screen.getByLabelText('Caller language'), 'hi-IN')
    await user.selectOptions(screen.getByLabelText('Interaction mode'), 'naturalistic')
    await user.click(screen.getByLabelText(/Affective dialog/))

    await user.click(screen.getByRole('checkbox', { name: /baseline-v1/ }))
    await user.click(screen.getByRole('checkbox', { name: /scenario-1/ }))
    await user.click(screen.getByRole('button', { name: 'Create without launching' }))

    expect(mocks.mutate).toHaveBeenCalledOnce()
    const request = mocks.mutate.mock.calls[0]?.[0]
    expect(request.launch).toBe(false)
    expect(request.run.simulator_config).toMatchObject({
      backend: 'gemini_live_native',
      model: 'gemini-live-2.5-flash-native-audio',
      voice: 'Aoede',
      language_code: 'hi-IN',
      interaction_mode: 'naturalistic',
      vad_mode: 'automatic',
      affective_dialog: true,
      state_driver: 'function_tool',
      condition_evidence_mode: 'model_claim_experimental',
      evidence_contract_version: 'model-claim-v1',
      simulator_release: 'vertex-live-native-v1',
      feature_flags: {
        live_native_enabled: true,
        affective_dialog_enabled: true,
        transactional_prefetch_enabled: false,
      },
    })
  })

  it('does not expose headline controls or misleading qualification copy', () => {
    render(
      <MemoryRouter>
        <RunDesigner />
      </MemoryRouter>,
    )

    expect(screen.queryByText(/Harness context/i)).not.toBeInTheDocument()
    expect(screen.queryByText(/reliable/i)).not.toBeInTheDocument()
    expect(screen.queryByText(/qualified run/i)).not.toBeInTheDocument()
    expect(screen.queryByRole('checkbox', { name: /prefetch/i })).not.toBeInTheDocument()
  })
})
