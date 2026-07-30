import { describe, expect, it } from 'vitest'
import { diffLine } from './TrialDrilldown'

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
