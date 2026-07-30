/**
 * Pure reducer over the WS /monitor/{run_id} wire protocol
 * (api/routers/monitor.py): snapshot → full grid, state → one cell,
 * heartbeat → liveness. Kept pure so it is unit-testable without a socket.
 */
import type { MonitorMessage } from '../api/types'

export interface StateChange {
  trial_id: string
  state: string
  previous: string | null
  at: number // ms epoch, client clock
}

export interface MonitorState {
  runId: string | null
  states: Record<string, string>
  /** most recent change first, capped */
  changes: StateChange[]
  lastHeartbeatAt: number | null
  heartbeatTrials: number | null
  connected: boolean
}

export const initialMonitorState: MonitorState = {
  runId: null,
  states: {},
  changes: [],
  lastHeartbeatAt: null,
  heartbeatTrials: null,
  connected: false,
}

const MAX_CHANGES = 200

export type MonitorAction =
  { kind: 'message'; message: MonitorMessage; at: number } | { kind: 'socket'; connected: boolean }

export function monitorReducer(state: MonitorState, action: MonitorAction): MonitorState {
  if (action.kind === 'socket') {
    return { ...state, connected: action.connected }
  }
  const { message, at } = action
  switch (message.type) {
    case 'snapshot':
      return {
        ...state,
        runId: message.run_id,
        states: { ...message.states },
        connected: true,
      }
    case 'state': {
      const change: StateChange = {
        trial_id: message.trial_id,
        state: message.state,
        previous: message.previous,
        at,
      }
      return {
        ...state,
        states: { ...state.states, [message.trial_id]: message.state },
        changes: [change, ...state.changes].slice(0, MAX_CHANGES),
      }
    }
    case 'heartbeat':
      return { ...state, lastHeartbeatAt: at, heartbeatTrials: message.trials }
    default:
      return state
  }
}

/** Counters shown next to the grid (§14 screen 4). */
export function monitorCounters(states: Record<string, string>) {
  const byState: Record<string, number> = {}
  for (const s of Object.values(states)) byState[s] = (byState[s] ?? 0) + 1
  const total = Object.keys(states).length
  return {
    total,
    byState,
    failedInfra: byState['failed_infra'] ?? 0,
    scored: byState['scored'] ?? 0,
    running: byState['running'] ?? 0,
  }
}
