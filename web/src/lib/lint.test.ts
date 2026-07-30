import { describe, expect, it } from 'vitest'
import { lintToolNames } from './lint'

describe('lintToolNames — TS mirror of scenario_gen.intake.lint_tool_names (§4.3)', () => {
  it('flags imperative verb-first names with an abstraction suggestion', () => {
    const findings = lintToolNames([{ name: 'take_photo' }])
    const warn = findings.find((f) => f.code === 'imperative_action_name')
    expect(warn).toBeDefined()
    expect(warn?.severity).toBe('warn')
    expect(warn?.suggestion).toBe('hardware_directive')
    expect(warn?.rationale).toContain('greedy')
  })

  it('suggests <remainder>_directive for non-hardware imperative names', () => {
    const [finding] = lintToolNames([{ name: 'send_email' }])
    expect(finding?.code).toBe('imperative_action_name')
    expect(finding?.suggestion).toBe('email_directive')
  })

  it('flags hardware suffixes even without a leading imperative verb', () => {
    const findings = lintToolNames([{ name: 'front_camera' }])
    expect(findings.some((f) => f.code === 'imperative_action_name')).toBe(true)
    expect(findings[0]?.suggestion).toBe('hardware_directive')
  })

  it('flags overly generic / short names as info', () => {
    const findings = lintToolNames([{ name: 'run' }, { name: 'zap' }])
    expect(findings).toHaveLength(2)
    expect(findings.every((f) => f.code === 'generic_name' && f.severity === 'info')).toBe(true)
  })

  it('a bare imperative verb gets both findings (warn + info), like the server lint', () => {
    const findings = lintToolNames([{ name: 'call' }])
    expect(findings.map((f) => f.code).sort()).toEqual(['generic_name', 'imperative_action_name'])
    expect(findings.find((f) => f.code === 'imperative_action_name')?.suggestion).toBe(
      'action_directive',
    )
  })

  it('accepts abstracted, descriptive names', () => {
    expect(lintToolNames([{ name: 'request_helper_rider' }, { name: 'get_active_order' }])).toEqual(
      [],
    )
  })
})
