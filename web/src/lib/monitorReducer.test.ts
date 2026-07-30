import { describe, expect, it } from 'vitest'
import type { MonitorMessage } from '../api/types'
import {
  initialMonitorState,
  monitorCounters,
  monitorReducer,
  type MonitorState,
} from './monitorReducer'

function feed(messages: MonitorMessage[], start: MonitorState = initialMonitorState): MonitorState {
  let state = start
  let at = 1_000
  for (const message of messages) {
    state = monitorReducer(state, { kind: 'message', message, at: (at += 1000) })
  }
  return state
}

describe('monitorReducer — WS /monitor/{run_id} protocol (snapshot/state/heartbeat)', () => {
  it('snapshot replaces the whole grid', () => {
    const state = feed([
      { type: 'snapshot', run_id: 'run-1', states: { t1: 'queued', t2: 'running' } },
    ])
    expect(state.runId).toBe('run-1')
    expect(state.states).toEqual({ t1: 'queued', t2: 'running' })
    expect(state.connected).toBe(true)
  })

  it('state events update single cells and accumulate a change log (newest first)', () => {
    const state = feed([
      { type: 'snapshot', run_id: 'run-1', states: { t1: 'queued', t2: 'queued' } },
      { type: 'state', trial_id: 't1', state: 'running', previous: 'queued' },
      { type: 'state', trial_id: 't1', state: 'completed', previous: 'running' },
      { type: 'state', trial_id: 't2', state: 'running', previous: 'queued' },
    ])
    expect(state.states).toEqual({ t1: 'completed', t2: 'running' })
    expect(state.changes.map((c) => `${c.trial_id}:${c.state}`)).toEqual([
      't2:running',
      't1:completed',
      't1:running',
    ])
  })

  it('a state event for an unseen trial adds it to the grid', () => {
    const state = feed([
      { type: 'snapshot', run_id: 'run-1', states: {} },
      { type: 'state', trial_id: 't9', state: 'running', previous: null },
    ])
    expect(state.states['t9']).toBe('running')
  })

  it('heartbeat records liveness without touching the grid', () => {
    const state = feed([
      { type: 'snapshot', run_id: 'run-1', states: { t1: 'running' } },
      { type: 'heartbeat', run_id: 'run-1', trials: 1 },
    ])
    expect(state.states).toEqual({ t1: 'running' })
    expect(state.lastHeartbeatAt).not.toBeNull()
    expect(state.heartbeatTrials).toBe(1)
  })

  it('a reconnect snapshot resyncs states dropped while offline', () => {
    let state = feed([
      { type: 'snapshot', run_id: 'run-1', states: { t1: 'queued' } },
      { type: 'state', trial_id: 't1', state: 'running', previous: 'queued' },
    ])
    state = monitorReducer(state, { kind: 'socket', connected: false })
    expect(state.connected).toBe(false)
    state = feed(
      [{ type: 'snapshot', run_id: 'run-1', states: { t1: 'scored', t2: 'failed_infra' } }],
      state,
    )
    expect(state.states).toEqual({ t1: 'scored', t2: 'failed_infra' })
    expect(state.connected).toBe(true)
  })

  it('counters roll up by state, incl. failed_infra', () => {
    const state = feed([
      {
        type: 'snapshot',
        run_id: 'run-1',
        states: { a: 'scored', b: 'scored', c: 'running', d: 'failed_infra' },
      },
    ])
    const counters = monitorCounters(state.states)
    expect(counters.total).toBe(4)
    expect(counters.scored).toBe(2)
    expect(counters.running).toBe(1)
    expect(counters.failedInfra).toBe(1)
    expect(counters.byState).toEqual({ scored: 2, running: 1, failed_infra: 1 })
  })
})
