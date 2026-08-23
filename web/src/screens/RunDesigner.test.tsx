import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'
import { VERTEX_LIVE_VOICES } from '../api/types'
import {
  freshRunId,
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
    expect(live.state_driver).toBe('harness_context')
    expect(live.simulator_release).toBe('vertex-live-native-v4-prefetched-transactional')
    expect(live.feature_flags.transactional_prefetch_enabled).toBe(true)
    expect(withInteractionMode(live, 'naturalistic').vad_mode).toBe('automatic')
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
      state_driver: 'harness_context',
      simulator_release: 'vertex-live-native-v4-prefetched-transactional',
      feature_flags: {
        live_native_enabled: true,
        affective_dialog_enabled: true,
        transactional_prefetch_enabled: true,
      },
    })
  })
})
