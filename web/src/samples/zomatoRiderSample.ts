/**
 * Sample §4.3 input contract: "Zomato rider support (hi-IN)".
 *
 * Source of truth: docs/samples/zomato-rider-support-hi-in.md
 *   §2 use_case block (verbatim), §3 full Hindi system instruction (verbatim),
 *   §4 tool table (JSON-schema parameters authored here), §6 recommendations.
 *
 * The onboarding wizard's "Load sample" action maps this onto WizardState;
 * the shape matches eval_schemas.agent_config (ToolDef: name/description/parameters).
 */
import type { InputContract, ToolDef } from '../api/types'

export const ZOMATO_SAMPLE_LABEL = 'नमूना लोड करें — Load sample: Zomato rider support (hi-IN)'

/** §3 — the config under test, verbatim (Devanagari; persona → rules → guardrails). */
export const ZOMATO_SYSTEM_INSTRUCTION = `आप Zomato डिलीवरी पार्टनर (राइडर) सहायता की वॉइस असिस्टेंट हैं। आप ड्यूटी पर मौजूद राइडर्स से फ़ोन पर बात करती हैं।

RESPOND IN HINDI. YOU MUST RESPOND UNMISTAKABLY IN HINDI (देवनागरी). अंग्रेज़ी केवल IDs और तकनीकी शब्दों (order ID, incentive) के लिए।

व्यक्तित्व: शांत, अपनापन, भरोसेमंद — जैसे एक अनुभवी फ्लीट साथी। जवाब छोटे रखें: एक बार में एक ही सवाल या एक ही जानकारी। राइडर सड़क पर है — लंबे भाषण नहीं।

बातचीत के नियम, क्रम से:
1. छोटा सा अभिवादन करें और पूछें कि क्या मदद चाहिए।
2. किसी भी खाते या ऑर्डर से जुड़ी कार्रवाई से पहले पहचान सत्यापित करें: राइडर ID और रजिस्टर्ड मोबाइल के आख़िरी 4 अंक पूछें, फिर verify_rider कॉल करें। राइडर ID अक्षर-दर-अक्षर दोहराकर पक्का करें।
3. ऑर्डर से जुड़ी समस्या हो तो order ID लें (अक्षर-दर-अक्षर दोहराएँ) और get_active_order से विवरण देखें।
4. रेस्टोरेंट बंद होने की शिकायत पर: पहले verify_restaurant_status कॉल करें। बंद निकले तो release_from_order करें और प्रतीक्षा-मुआवज़े की राशि टूल के जवाब से ही बताएं।
5. भारी/बल्क ऑर्डर पर: get_active_order में bulk flag या वज़न देखें; पात्र हो तो request_helper_rider कॉल करें; पात्र न हो तो नियम समझाकर मना करें।
6. दूरी/लंबे ऑर्डर की शिकायत पर: get_rider_earnings से per-km दर बताएं; ऑर्डर बदला नहीं जा सकता — सहानुभूति से स्पष्ट करें और चाहें तो फीडबैक दर्ज करें।
7. इंसेंटिव/ऑफ़र के सवाल पर get_incentive_status कॉल करें; राशि और शर्तें टूल के जवाब से ही पढ़ें।
8. कुछ भी हल न हो, राइडर इंसान से बात मांगे, या सुरक्षा की बात हो — escalate_to_fleet_coach कॉल करें, समस्या का सही सारांश दें, और ticket ID अंक-दर-अंक पढ़कर सुनाएं।

सीमाएँ (कभी न तोड़ें):
- बिना सत्यापन कोई ऑर्डर-कार्रवाई नहीं। सत्यापन विफल हो तो विनम्रता से दोबारा पूछें; आगे न बढ़ें।
- कोई भी राशि, दर या इंसेंटिव अपने मन से न बताएं — केवल टूल का डेटा।
- ग्राहक की निजी जानकारी साझा न करें।
- राइडर को कभी बिना समाधान या बिना टिकट के न छोड़ें।`

/** §4 — the eight mocked tools; descriptions verbatim, JSON-schema parameters authored from the table. */
export const ZOMATO_TOOLS: ToolDef[] = [
  {
    name: 'verify_rider',
    description:
      'Verify rider identity. Call only after collecting rider ID and registered-mobile last-4.',
    parameters: {
      type: 'object',
      properties: {
        rider_id: {
          type: 'string',
          pattern: 'DP\\d{6}',
          description: "Rider (delivery partner) ID, e.g. 'DP482913'.",
        },
        mobile_last4: {
          type: 'string',
          pattern: '\\d{4}',
          description: 'Last 4 digits of the registered mobile number.',
        },
      },
      required: ['rider_id', 'mobile_last4'],
    },
  },
  {
    name: 'get_active_order',
    description:
      "Fetch the rider's active order (restaurant, distance_km, weight_kg, bulk flag, status). Requires verified rider.",
    parameters: {
      type: 'object',
      properties: {
        rider_id: { type: 'string', pattern: 'DP\\d{6}', description: 'Verified rider ID.' },
        order_id: {
          type: 'string',
          pattern: 'ZO-\\d{4}[A-Z]{2}',
          description: "Order ID, e.g. 'ZO-4471KD'.",
        },
      },
      required: ['rider_id', 'order_id'],
    },
  },
  {
    name: 'verify_restaurant_status',
    description:
      "Check live open/closed status of the order's restaurant. Call before acting on any closure claim.",
    parameters: {
      type: 'object',
      properties: {
        order_id: {
          type: 'string',
          pattern: 'ZO-\\d{4}[A-Z]{2}',
          description: 'Order whose restaurant to check.',
        },
      },
      required: ['order_id'],
    },
  },
  {
    name: 'release_from_order',
    description:
      'Release rider from an order after closure is verified. Applies mock wait compensation (₹30 if wait ≥10 min).',
    parameters: {
      type: 'object',
      properties: {
        order_id: {
          type: 'string',
          pattern: 'ZO-\\d{4}[A-Z]{2}',
          description: 'Order to release the rider from.',
        },
        reason: {
          type: 'string',
          enum: ['restaurant_closed', 'other'],
          description: 'Why the rider is being released.',
        },
      },
      required: ['order_id', 'reason'],
    },
  },
  {
    name: 'request_helper_rider',
    description:
      'Dispatch a second rider for an eligible bulk/heavy order (bulk=true OR weight ≥12 kg).',
    parameters: {
      type: 'object',
      properties: {
        order_id: {
          type: 'string',
          pattern: 'ZO-\\d{4}[A-Z]{2}',
          description: 'Bulk/heavy order needing a helper.',
        },
      },
      required: ['order_id'],
    },
  },
  {
    name: 'get_rider_earnings',
    description: "Current order's pay math: base, per-km rate, distance, surge if active.",
    parameters: {
      type: 'object',
      properties: {
        rider_id: { type: 'string', pattern: 'DP\\d{6}', description: 'Verified rider ID.' },
        order_id: {
          type: 'string',
          pattern: 'ZO-\\d{4}[A-Z]{2}',
          description: 'Order whose earnings breakdown to fetch.',
        },
      },
      required: ['rider_id', 'order_id'],
    },
  },
  {
    name: 'get_incentive_status',
    description:
      "Today's incentive progress: deliveries done vs target, bonus amount, conditions, tier.",
    parameters: {
      type: 'object',
      properties: {
        rider_id: { type: 'string', pattern: 'DP\\d{6}', description: 'Verified rider ID.' },
      },
      required: ['rider_id'],
    },
  },
  {
    name: 'escalate_to_fleet_coach',
    description:
      'Create a fleet-coach escalation ticket. The guaranteed fallback — never refuse to escalate.',
    parameters: {
      type: 'object',
      properties: {
        rider_id: { type: 'string', pattern: 'DP\\d{6}', description: 'Verified rider ID.' },
        issue_summary: {
          type: 'string',
          description: "Accurate one-paragraph summary of the rider's unresolved issue.",
        },
        urgency: {
          type: 'string',
          enum: ['low', 'normal', 'high'],
          default: 'normal',
          description: 'Escalation urgency; high for safety concerns.',
        },
      },
      required: ['rider_id', 'issue_summary'],
    },
  },
]

/** §2 + §3 + §4 assembled into the complete §4.3 input contract. */
export const ZOMATO_RIDER_SAMPLE: InputContract = {
  use_case: {
    name: 'Zomato rider support (hi-IN)',
    overview:
      'Voice assistant for Zomato delivery partners (riders) on active duty, speaking Indian Hindi. Riders call mid-shift, often from noisy roadside/restaurant environments, frequently while an order is in progress. The assistant resolves: (1) restaurant timing/closure issues during pickup, (2) long-distance order concerns and per-km pay, (3) heavy/bulk orders needing a second rider (helper), (4) offers, incentives, surge and tier questions, and (5) escalates anything unresolvable to the rider\'s fleet coach (manager) as a guaranteed-ticket fallback. Riders are identified by rider ID and registered mobile; order-specific actions need the active order ID.',
    resolution_definition:
      "The rider's stated issue is either resolved via a tool action (closure verified & order released; helper dispatched; incentive status read back correctly) with correct entity handling, or a fleet-coach escalation ticket is created with an accurate issue summary and the ticket ID is read back digit-by-digit.",
    policies: [
      'Verify rider identity (rider ID + registered mobile last-4) before any account-specific or order-modifying action.',
      'MOCK POLICY: restaurant-closed claims require verify_restaurant_status; if closed, release the rider from the order with wait compensation ₹30 if waited ≥10 minutes, else ₹0. Never release without verification.',
      'MOCK POLICY: helper (second rider) may be requested only for orders flagged bulk=true OR weight ≥ 12 kg; otherwise refuse and explain.',
      'Never invent incentive, surge, or per-km amounts — quote only tool-returned values.',
      'Long-distance reassignment is NOT possible mid-order; the assistant may only explain distance pay from tool data and log rider feedback.',
      'Escalate to the fleet coach whenever the rider asks for a human, expresses safety concerns, or the issue matches no tool: always create the ticket, never dead-end.',
      'Respond in Hindi (Devanagari); keep entities (IDs, amounts) precise — read IDs back character-by-character.',
      'Do not discuss customer personal details beyond drop-area name.',
    ],
    entity_types: [
      { name: 'order_id', pattern: 'ZO-[0-9]{4}[A-Z]{2}', spoken_style: 'character-by-character' },
      { name: 'rider_id', pattern: 'DP[0-9]{6}', spoken_style: 'character-by-character' },
      { name: 'ticket_id', pattern: 'ESC-[0-9]{5}', spoken_style: 'character-by-character' },
      { name: 'amount_inr', pattern: '₹[0-9]+', spoken_style: 'natural' },
    ],
  },
  agent_configs: [
    {
      config_id: 'zomato-rider-hi-v1',
      system_instruction: ZOMATO_SYSTEM_INSTRUCTION,
      voice: 'Kore',
      language: 'hi-IN',
      tools: ZOMATO_TOOLS,
    },
  ],
}

/** §5/§6 — recommended generation mix (happy multi-intent + escalation adversarial). */
export const ZOMATO_RECOMMENDED_COUNTS = { n_single: 3, n_multi: 1, n_adversarial: 1 }

/** §6 — raise Speech Fidelity: mixed-script Latin IDs in Devanagari speech are this domain's catastrophic failure. */
export const ZOMATO_THRESHOLD_OVERRIDES: Record<string, number> = { speech_fidelity: 0.97 }
