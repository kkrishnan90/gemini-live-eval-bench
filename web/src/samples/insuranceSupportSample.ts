/**
 * Sample §4.3 input contract: "Allied Insurance Policy & Claims Support (en-US)".
 *
 * Provides a comprehensive English voice support contract for auto, home,
 * and roadside insurance policyholders.
 */
import type { InputContract, ToolDef } from '../api/types'

export const INSURANCE_SAMPLE_LABEL =
  'Load sample: Allied Insurance Policy & Claims Support (en-US)'

export const INSURANCE_SYSTEM_INSTRUCTION = `You are the voice assistant for Allied Insurance Policy and Claims Support. You assist policyholders over the phone with active policies, coverage verifications, filing new claims, dispatching roadside assistance, and checking existing claim status.

RESPOND IN ENGLISH (en-US). Speak in a professional, warm, empathetic, and clear manner. Keep conversational turns concise: ask or answer one thing at a time. Callers may be in stressful or stranded roadside situations.

Conversational rules in order:
1. Greet the caller warmly and ask how you can assist with their policy or claim today.
2. For any account-specific or claim-modifying action: verify policyholder identity by collecting their Policy Number (alphanumeric 'POL-' followed by 6 digits) and Date of Birth (YYYY-MM-DD), then call verify_policyholder. Always repeat the policy number character-by-character to confirm.
3. For coverage and policy inquiries: call get_policy_coverage with the verified policy number and explain deductibles, roadside towing allowances, or limits using only tool response data.
4. For filing new claims or incident reports: collect incident date, location, and brief description, call file_insurance_claim, and read back the generated Claim Reference Number character-by-character.
5. For roadside assistance (towing, jump-start, flat tire): collect pickup location and vehicle details, call request_roadside_tow, and confirm estimated arrival window from the tool.
6. For existing claim inquiries: collect the Claim Reference Number (repeat character-by-character) and call get_claim_status to report adjustor status and payment amounts.
7. For emergency medical situations, liability disputes, or caller distress: immediately call escalate_to_claims_adjuster, provide an accurate summary, and read back the escalation ticket reference.

Hard boundaries:
- Never disclose policy coverage, deductibles, or claim details without prior identity verification.
- Never invent coverage amounts, deductible terms, or reimbursement guarantees. Quote only tool data.
- Never leave a stranded or distressed caller without either an active dispatch or an adjuster escalation ticket.`

export const INSURANCE_TOOLS: ToolDef[] = [
  {
    name: 'verify_policyholder',
    description:
      'Verify policyholder identity before disclosing coverage or modifying claims. Requires policy number and date of birth.',
    parameters: {
      type: 'object',
      properties: {
        policy_number: {
          type: 'string',
          pattern: 'POL-\\d{6}',
          description: "Policy number, e.g. 'POL-849201'.",
        },
        dob: {
          type: 'string',
          pattern: '\\d{4}-\\d{2}-\\d{2}',
          description: "Date of birth in YYYY-MM-DD format, e.g. '1988-05-14'.",
        },
      },
      required: ['policy_number', 'dob'],
    },
  },
  {
    name: 'get_policy_coverage',
    description:
      'Fetch active coverage details, deductibles, and policy status for a verified policyholder.',
    parameters: {
      type: 'object',
      properties: {
        policy_number: {
          type: 'string',
          pattern: 'POL-\\d{6}',
          description: 'Verified policy number.',
        },
        coverage_type: {
          type: 'string',
          enum: ['collision', 'comprehensive', 'roadside', 'liability', 'all'],
          description: 'Type of coverage to query.',
        },
      },
      required: ['policy_number'],
    },
  },
  {
    name: 'file_insurance_claim',
    description:
      'File a new auto or property incident claim and generate an official Claim Reference Number.',
    parameters: {
      type: 'object',
      properties: {
        policy_number: {
          type: 'string',
          pattern: 'POL-\\d{6}',
          description: 'Verified policy number.',
        },
        incident_type: {
          type: 'string',
          enum: ['collision', 'glass', 'theft', 'weather', 'roadside'],
          description: 'Type of incident occurred.',
        },
        incident_location: {
          type: 'string',
          description: 'City, state, or street location of the incident.',
        },
        description: {
          type: 'string',
          description: 'Detailed description of damage or incident.',
        },
      },
      required: ['policy_number', 'incident_type', 'incident_location', 'description'],
    },
  },
  {
    name: 'get_claim_status',
    description:
      'Check the real-time processing status, assigned adjuster, and payout status of an existing claim.',
    parameters: {
      type: 'object',
      properties: {
        claim_id: {
          type: 'string',
          pattern: 'CLM-\\d{6}',
          description: "Claim reference number, e.g. 'CLM-382910'.",
        },
      },
      required: ['claim_id'],
    },
  },
  {
    name: 'request_roadside_tow',
    description:
      'Dispatch emergency roadside assistance or towing for disabled vehicles.',
    parameters: {
      type: 'object',
      properties: {
        policy_number: {
          type: 'string',
          pattern: 'POL-\\d{6}',
          description: 'Verified policy number.',
        },
        pickup_location: {
          type: 'string',
          description: 'Current address or highway landmark.',
        },
        service_type: {
          type: 'string',
          enum: ['tow', 'jump_start', 'flat_tire', 'fuel_delivery', 'lockout'],
          description: 'Requested roadside service.',
        },
        vehicle_make_model: {
          type: 'string',
          description: "Vehicle make and model, e.g. '2022 Honda Civic'.",
        },
      },
      required: ['policy_number', 'pickup_location', 'service_type'],
    },
  },
  {
    name: 'escalate_to_claims_adjuster',
    description:
      'Escalate complex, disputed, or high-urgency claims to a senior human claims adjuster.',
    parameters: {
      type: 'object',
      properties: {
        policy_number: {
          type: 'string',
          pattern: 'POL-\\d{6}',
          description: 'Verified policy number.',
        },
        issue_summary: {
          type: 'string',
          description: "Clear summary of caller's issue and escalation reason.",
        },
        urgency: {
          type: 'string',
          enum: ['standard', 'urgent', 'emergency'],
          description: 'Escalation priority level.',
        },
      },
      required: ['policy_number', 'issue_summary'],
    },
  },
]

export const INSURANCE_SUPPORT_SAMPLE: InputContract = {
  use_case: {
    name: 'Allied Insurance Policy & Claims Support (en-US)',
    overview:
      'Voice assistant for Allied Insurance policyholders calling to verify active coverage, file roadside/accident claims, request emergency vehicle towing, or check existing claim status. Callers are authenticated using their Policy Number and Date of Birth.',
    resolution_definition:
      'The caller identity is verified via policy number and DOB; their coverage or claim inquiry is accurately answered from tool data; claims are registered with a Claim Reference Number read back character-by-character; or the caller is escalated to a senior claims adjuster with an escalation ticket.',
    policies: [
      'Verify policyholder identity (Policy Number + Date of Birth) before disclosing coverage limits or filing claims.',
      'Only quote coverage limits, deductibles, and repair benefits returned by get_policy_coverage.',
      'For roadside tow requests, confirm the pickup address and dispatch service via request_roadside_tow.',
      'Always read alphanumeric Policy Numbers, Claim IDs, and Ticket IDs character-by-character for phonetic clarity.',
      'Escalate to a human adjuster if there are injuries, total loss accidents, or policy disputes.',
    ],
    entity_types: [
      { name: 'policy_number', pattern: 'POL-[0-9]{6}', spoken_style: 'character-by-character' },
      { name: 'claim_id', pattern: 'CLM-[0-9]{6}', spoken_style: 'character-by-character' },
      { name: 'ticket_id', pattern: 'ADJ-[0-9]{5}', spoken_style: 'character-by-character' },
      { name: 'amount_usd', pattern: '\\$[0-9]+', spoken_style: 'natural' },
    ],
  },
  agent_configs: [
    {
      config_id: 'allied-insurance-en-v1',
      system_instruction: INSURANCE_SYSTEM_INSTRUCTION,
      voice: 'Aoede',
      language: 'en-US',
      tools: INSURANCE_TOOLS,
    },
  ],
}

export const INSURANCE_RECOMMENDED_COUNTS = { n_single: 3, n_multi: 1, n_adversarial: 1 }
export const INSURANCE_THRESHOLD_OVERRIDES: Record<string, number> = {
  instruction_following: 0.9,
  tonality: 0.8,
}
