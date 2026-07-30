/**
 * Pure TS mirror of the §4.3 tool-naming lint
 * (services/scenario-gen/src/scenario_gen/intake.py::lint_tool_names).
 *
 * ADVISORY ONLY: this mirror gives instant feedback while typing in the
 * onboarding wizard; the authoritative lint runs server-side at scenario
 * generation. Keep the two rule sets in sync.
 */

export interface LintFinding {
  tool_name: string
  severity: 'info' | 'warn'
  code: 'imperative_action_name' | 'generic_name'
  message: string
  suggestion: string | null
  rationale: string
}

export const IMPERATIVE_VERBS = new Set([
  'take',
  'click',
  'send',
  'open',
  'delete',
  'start',
  'stop',
  'capture',
  'call',
  'dial',
  'play',
  'record',
])

const HARDWARE_PATTERN = /_(photo|picture|camera)s?($|_)/
export const GENERIC_NAMES = new Set(['run', 'do', 'go', 'act', 'exec'])
export const GENERIC_MIN_LEN = 6

const GREEDY_RATIONALE =
  'Action-suggestive tool names trigger greedy tool-calling: the Live model ' +
  'invokes them on noise or off-topic utterances (~99% spurious calls observed ' +
  'in production before abstraction, ~1% after). Abstract the name and move the ' +
  'action semantics into an enum parameter + description, then A/B both configs ' +
  '(Tool Call Validity diagnostic, §9.7).'

function suggestAbstraction(name: string, verb: string | null): string {
  if (HARDWARE_PATTERN.test(`_${name}_`) || HARDWARE_PATTERN.test(name)) {
    return 'hardware_directive'
  }
  let remainder = name
  if (verb && name.startsWith(verb + '_')) remainder = name.slice(verb.length + 1)
  else if (verb && name === verb) remainder = ''
  remainder = remainder.replace(/^_+|_+$/g, '')
  return remainder ? `${remainder}_directive` : 'action_directive'
}

export function lintToolNames(tools: { name: string }[]): LintFinding[] {
  const findings: LintFinding[] = []
  for (const tool of tools) {
    const name = tool.name.trim().toLowerCase()
    const leadingVerb = name.split('_')[0] ?? ''
    const imperative = IMPERATIVE_VERBS.has(leadingVerb)
    const hardware = HARDWARE_PATTERN.test(`_${name}`)

    if (imperative || hardware) {
      const suggestion = suggestAbstraction(name, imperative ? leadingVerb : null)
      const what = imperative
        ? `leads with the imperative action verb '${leadingVerb}'`
        : 'names a physical device action'
      findings.push({
        tool_name: tool.name,
        severity: 'warn',
        code: 'imperative_action_name',
        message:
          `tool name '${tool.name}' ${what}; consider testing an abstracted ` +
          `variant such as '${suggestion}' as a second agent_config`,
        suggestion,
        rationale: GREEDY_RATIONALE,
      })
    }

    if (GENERIC_NAMES.has(name) || name.length < GENERIC_MIN_LEN) {
      findings.push({
        tool_name: tool.name,
        severity: 'info',
        code: 'generic_name',
        message:
          `tool name '${tool.name}' is overly generic (short or a bare verb); ` +
          'the model cannot infer when to call it, which encourages greedy tool-calling',
        suggestion: null,
        rationale: GREEDY_RATIONALE,
      })
    }
  }
  return findings
}
