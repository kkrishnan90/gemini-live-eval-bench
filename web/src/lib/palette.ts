/**
 * Chart + state palette, instantiated from the dataviz method's validated
 * reference palette (brand-neutral placeholder — swap per deployment).
 * Categorical slots keep their FIXED order; status colors are reserved for
 * lifecycle states and always ship with a label, never color alone.
 */

export const CATEGORICAL_LIGHT = [
  '#2a78d6', // 1 blue
  '#1baf7a', // 2 aqua
  '#eda100', // 3 yellow
  '#008300', // 4 green
  '#4a3aa7', // 5 violet
  '#e34948', // 6 red
  '#e87ba4', // 7 magenta
  '#eb6834', // 8 orange
] as const

export const CATEGORICAL_DARK = [
  '#3987e5',
  '#199e70',
  '#c98500',
  '#008300',
  '#9085e9',
  '#e66767',
  '#d55181',
  '#d95926',
] as const

/** Fixed-order categorical assignment: agent configs get slots by first appearance. */
export function seriesColor(index: number, dark: boolean): string {
  const ramp = dark ? CATEGORICAL_DARK : CATEGORICAL_LIGHT
  return ramp[Math.min(index, ramp.length - 1)] ?? ramp[0]
}

/** Status palette (reserved; icon+label always accompanies it). */
export const STATUS = {
  good: '#0ca30c',
  warning: '#fab219',
  serious: '#ec835a',
  critical: '#d03b3b',
} as const

/**
 * Trial lifecycle (§5.2) → color roles. Transit states use the sequential
 * blue ramp (they are stages of one progression); terminal states use the
 * reserved status palette. The monitor grid always shows the legend with
 * labels and counts — state is never encoded by color alone.
 */
export const TRIAL_STATE_COLORS: Record<string, { light: string; dark: string; label: string }> = {
  queued: { light: '#c3c2b7', dark: '#52514e', label: 'Queued' },
  provisioning: { light: '#9ec5f4', dark: '#1c5cab', label: 'Provisioning' },
  running: { light: '#3987e5', dark: '#3987e5', label: 'Running' },
  recovering: { light: '#fab219', dark: '#fab219', label: 'Recovering' },
  completed: { light: '#256abf', dark: '#256abf', label: 'Completed' },
  validating: { light: '#86b6ef', dark: '#184f95', label: 'Validating' },
  regenerating: { light: '#ec835a', dark: '#ec835a', label: 'Regenerating' },
  scoring: { light: '#1c5cab', dark: '#6da7ec', label: 'Scoring' },
  scored: { light: '#0ca30c', dark: '#0ca30c', label: 'Scored' },
  failed_infra: { light: '#d03b3b', dark: '#d03b3b', label: 'Failed (infra)' },
}

export function trialStateColor(state: string, dark: boolean): string {
  const entry = TRIAL_STATE_COLORS[state]
  if (!entry) return dark ? '#52514e' : '#c3c2b7'
  return dark ? entry.dark : entry.light
}

/**
 * Diverging scale for the perturbation Δ heatmap: blue↔red with a neutral
 * gray midpoint (dataviz diverging pair). Δ < 0 (perturbation hurts) maps to
 * the red arm; Δ > 0 to the blue arm. |Δ| = domain saturates the arm.
 */
const BLUE_ARM_LIGHT = ['#f0efec', '#b7d3f6', '#6da7ec', '#2a78d6', '#184f95']
const RED_ARM_LIGHT = ['#f0efec', '#f6c4c4', '#ee8583', '#e34948', '#a32222']
const BLUE_ARM_DARK = ['#383835', '#1c5cab', '#3987e5', '#6da7ec', '#9ec5f4']
const RED_ARM_DARK = ['#383835', '#8f2b2b', '#d03b3b', '#e66767', '#f0a3a3']

export function divergingColor(delta: number, domain: number, dark: boolean): string {
  const arm =
    delta >= 0 ? (dark ? BLUE_ARM_DARK : BLUE_ARM_LIGHT) : dark ? RED_ARM_DARK : RED_ARM_LIGHT
  const t = Math.min(1, Math.abs(delta) / (domain || 1))
  const idx = Math.min(arm.length - 1, Math.round(t * (arm.length - 1)))
  return arm[idx] ?? arm[0]!
}

/** Ink that clears the heatmap cell fill: dark ink on the light half of each arm. */
export function divergingInk(delta: number, domain: number, dark: boolean): string {
  const t = Math.min(1, Math.abs(delta) / (domain || 1))
  if (dark) return t < 0.35 ? '#ffffff' : '#ffffff'
  return t >= 0.6 ? '#ffffff' : '#0b0b0b'
}
