import { describe, expect, it, vi } from 'vitest'
import { diffLine } from './TrialDrilldown'
import { Transport } from '../drilldown/Transport'

describe('diffLine — plain-language DB diff for the task_completion scorecard', () => {
  it('renders changed / removed / added kinds readably', () => {
    expect(
      diffLine({ kind: 'changed', path: 'orders.ZO-1.status', expected: 'released', actual: 'at_restaurant' }),
    ).toBe('orders.ZO-1.status — expected "released", got "at_restaurant"')
    expect(diffLine({ kind: 'removed', path: 'orders.ZO-1.helper_dispatched', expected: true })).toBe(
      'orders.ZO-1.helper_dispatched — expected true, but it was never set',
    )
    expect(diffLine({ kind: 'added', path: 'riders.DP1.verified', actual: true })).toBe(
      'riders.DP1.verified — unexpectedly set to true',
    )
  })
})

describe('Transport — continuous playback without slicing', () => {
  it('instantiates with continuous parameters and disables silence skipping', () => {
    const transport = new Transport(null, null, 10_000, { skipSilences: true })
    expect(transport.skipSilences).toBe(false)
    transport.skipSilences = true
    expect(transport.skipSilences).toBe(false)
    expect(transport.playing).toBe(false)
    expect(transport.positionMs()).toBe(0)
  })

  it('supports legacy constructor signature gracefully', () => {
    const transport = new Transport(null, null, [], [], [], 5000, { skipSilences: true })
    expect(transport.skipSilences).toBe(false)
    expect(transport.positionMs()).toBe(0)
  })

  it('seeks and clamps within [0, durationMs]', () => {
    const transport = new Transport(null, null, 10_000)
    transport.seek(2500)
    expect(transport.positionMs()).toBe(2500)
    transport.seek(-500)
    expect(transport.positionMs()).toBe(0)
    transport.seek(15_000)
    expect(transport.positionMs()).toBe(10_000)
  })

  it('handles pause and dispose safely', () => {
    const onEnded = vi.fn()
    const transport = new Transport(null, null, 8000, { onEnded })
    transport.seek(1000)
    transport.pause()
    expect(transport.playing).toBe(false)
    expect(transport.positionMs()).toBe(1000)
    transport.dispose()
    expect(transport.playing).toBe(false)
  })
})

