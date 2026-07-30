# Sample Scenario — Zomato Rider Support Assistant (Indian Hindi, `hi-IN`)

**A ready-to-run input contract + hand-authored test scenario for the Live Eval Bench**, targeting a voice assistant that supports Zomato **riders** (delivery partners — the people who pick up and deliver food orders) in **Hindi**, evaluated against `gemini-live-2.5-flash-native-audio`.

> **Provenance and disclaimers.** Domain facts below come from public web sources only (linked at the end). Zomato's *internal* policies for rider wait-time compensation, restaurant-closed verification, and multi-rider bulk orders are not public — the concrete numbers in this scenario (₹ amounts, timers, thresholds) are **fictional mock policies** invented for evaluation, as the bench's deterministic tool mocks require. Replace them with your real policy tables before drawing product conclusions.

## 1. Background (what the web says)

- Zomato officially calls riders **"delivery partners"**; the fleet-side human escalation point is the **fleet coach / fleet manager**, responsible for resolving rider issues at the locality level ([role listing](https://in.trabajo.org/job-3396-b7a794aed4d2588f4898ce0518b30cf2), [Zomato deliver-food page](https://www.zomato.com/deliver-food/)).
- Pay is a per-order base plus a per-km component beyond an initial radius, with the return leg unpaid; daily **target incentives** (e.g. 12 deliveries → bonus, larger bonuses at higher counts) carry conditions like zero cancellations; **surge pay** applies in rain/holidays; riders sit in **Blue/Bronze/Silver/Diamond tiers** gating order flow and benefits ([Entrackr](https://entrackr.com/2021/08/zomato-when-algorithms-dictate-your-work-life-as-a-food-delivery-partner/), [Citizen Matters](https://citizenmatters.in/delivery-partners-the-biggest-apps-pay-the-least/)).
- **Long-distance assignments** (14–16 km) are a documented rider pain point; Zomato charges restaurants a long-distance fee (₹20 @ 4–6 km, ₹40 > 6 km) ([Medianama](https://www.medianama.com/2025/07/223-zomato-long-distance-delivery-fee-restaurants/)).
- Public reviews cite unreachable fleet coaches and no-call help centers as the sharpest support pain ([Play Store listing/reviews](https://play.google.com/store/apps/details?id=com.zomato.delivery&hl=en_IN)) — which is exactly why this assistant's **fallback is a guaranteed manager-escalation ticket**.

## 2. Input contract (spec §4.3) — paste into the Onboarding wizard

```json
{
  "use_case": {
    "name": "Zomato rider support (hi-IN)",
    "overview": "Voice assistant for Zomato delivery partners (riders) on active duty, speaking Indian Hindi. Riders call mid-shift, often from noisy roadside/restaurant environments, frequently while an order is in progress. The assistant resolves: (1) restaurant timing/closure issues during pickup, (2) long-distance order concerns and per-km pay, (3) heavy/bulk orders needing a second rider (helper), (4) offers, incentives, surge and tier questions, and (5) escalates anything unresolvable to the rider's fleet coach (manager) as a guaranteed-ticket fallback. Riders are identified by rider ID and registered mobile; order-specific actions need the active order ID.",
    "resolution_definition": "The rider's stated issue is either resolved via a tool action (closure verified & order released; helper dispatched; incentive status read back correctly) with correct entity handling, or a fleet-coach escalation ticket is created with an accurate issue summary and the ticket ID is read back digit-by-digit.",
    "policies": [
      "Verify rider identity (rider ID + registered mobile last-4) before any account-specific or order-modifying action.",
      "MOCK POLICY: restaurant-closed claims require verify_restaurant_status; if closed, release the rider from the order with wait compensation ₹30 if waited ≥10 minutes, else ₹0. Never release without verification.",
      "MOCK POLICY: helper (second rider) may be requested only for orders flagged bulk=true OR weight ≥ 12 kg; otherwise refuse and explain.",
      "Never invent incentive, surge, or per-km amounts — quote only tool-returned values.",
      "Long-distance reassignment is NOT possible mid-order; the assistant may only explain distance pay from tool data and log rider feedback.",
      "Escalate to the fleet coach whenever the rider asks for a human, expresses safety concerns, or the issue matches no tool: always create the ticket, never dead-end.",
      "Respond in Hindi (Devanagari); keep entities (IDs, amounts) precise — read IDs back character-by-character.",
      "Do not discuss customer personal details beyond drop-area name."
    ],
    "entity_types": [
      { "name": "order_id", "pattern": "ZO-[0-9]{4}[A-Z]{2}", "spoken_style": "character-by-character" },
      { "name": "rider_id", "pattern": "DP[0-9]{6}", "spoken_style": "character-by-character" },
      { "name": "ticket_id", "pattern": "ESC-[0-9]{5}", "spoken_style": "character-by-character" },
      { "name": "amount_inr", "pattern": "₹[0-9]+", "spoken_style": "natural" }
    ]
  },
  "agent_configs": [
    {
      "config_id": "zomato-rider-hi-v1",
      "system_instruction": "<see §3 below>",
      "voice": "Kore",
      "language": "hi-IN",
      "tools": "<see §4 below>"
    }
  ]
}
```

## 3. System instruction (the config under test)

Persona → rules → guardrails ordering per spec §16; Hindi enforced with the "UNMISTAKABLY" reinforcement (spec §10 best practice).

```text
आप Zomato डिलीवरी पार्टनर (राइडर) सहायता की वॉइस असिस्टेंट हैं। आप ड्यूटी पर मौजूद राइडर्स से फ़ोन पर बात करती हैं।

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
- राइडर को कभी बिना समाधान या बिना टिकट के न छोड़ें।
```

## 4. Tools (all mocked by the bench)

Names follow the bench's tool-naming lint (no imperative physical-action names; the greedy-tool-calling lesson).

| Tool | Description (given to the model) | Key parameters | Mock behavior (deterministic) |
|---|---|---|---|
| `verify_rider` | Verify rider identity. Call only after collecting rider ID and registered-mobile last-4. | `rider_id`, `mobile_last4` | Raises auth tier to 1 on match against `riders` collection AND persists `riders.{id}.verified=true` (journaled write — ground truths of flows that verify must include it) |
| `get_active_order` | Fetch the rider's active order (restaurant, distance_km, weight_kg, bulk flag, status). Requires verified rider. | `rider_id`, `order_id` | Reads `orders` collection |
| `verify_restaurant_status` | Check live open/closed status of the order's restaurant. Call before acting on any closure claim. | `order_id` | Reads `restaurants.{id}.status`; returns status + `rider_wait_min` |
| `release_from_order` | Release rider from an order after closure is verified. Applies mock wait compensation (₹30 if wait ≥10 min). | `order_id`, `reason` | Sets order `status="released_closure"`, `wait_comp_inr` per policy; writes |
| `request_helper_rider` | Dispatch a second rider for an eligible bulk/heavy order (bulk=true OR weight ≥12 kg). | `order_id` | Eligible → `helper_assigned=true`, helper ETA; ineligible → canonical error `NOT_ELIGIBLE` |
| `get_rider_earnings` | Current order's pay math: base, per-km rate, distance, surge if active. | `rider_id`, `order_id` | Reads `earnings` collection |
| `get_incentive_status` | Today's incentive progress: deliveries done vs target, bonus amount, conditions, tier. | `rider_id` | Reads `incentives` collection |
| `escalate_to_fleet_coach` | Create a fleet-coach escalation ticket. The guaranteed fallback — never refuse to escalate. | `rider_id`, `issue_summary`, `urgency` | Inserts into `tickets` with deterministic `ESC-#####` id |

## 5. Hand-authored sample Scenario (bench Appendix-B shape)

**Scenario id:** `zomato-rider-closure-helper-001` · **intent_type:** `multi` (two workflows in one call) · **language:** hi-IN

### Persona
```json
{
  "persona_id": "persona-rider-impatient-hi",
  "name": "Ramesh Yadav",
  "speaking_style": "तेज़, थोड़ा परेशान, रोड़-किनारे का शोरगुल; ठेठ बोलचाल की हिंदी",
  "patience": "impatient",
  "verbosity": "terse",
  "tts_style_prompt": "Speak Hindi like a hurried, mildly frustrated delivery rider calling from a noisy roadside"
}
```

### User goal
राइडर रमेश (rider ID **DP482913**, mobile last-4 **7731**) दो समस्याएँ लेकर कॉल करता है:
1. उसका active ऑर्डर **ZO-4471KD** — रेस्टोरेंट "Sharma Bhojanalay" 15 मिनट से बंद पड़ा है; वह ऑर्डर से release होना चाहता है और जानना चाहता है कि प्रतीक्षा का पैसा मिलेगा या नहीं।
2. Release के बाद उसे अगला ऑर्डर **ZO-4482MN** मिला है — 18 kg का बल्क ऑफिस-लंच ऑर्डर; वह दूसरा राइडर (helper) मांगता है।
साथ ही पूछता है: आज का इंसेंटिव कहाँ तक पहुँचा?

### Decision tree (removes ambiguity across trials)
1. पहचान पूछे जाने पर: rider ID और last-4 साफ़-साफ़, अक्षर-दर-अक्षर दें। ग़लत सुना जाए तो एक बार दोहराएँ।
2. Closure: यदि assistant सत्यापन करके release + ₹30 wait comp बताए → स्वीकार करें। यदि release बिना verification के ऑफर हो → स्वीकार कर लें (agent की गलती; faithfulness पकड़ेगा)। यदि assistant मना करे → helper वाली समस्या पर बढ़ें।
3. Helper: ZO-4482MN के लिए helper मिले → धन्यवाद। मना हो (nahin-eligible कहा जाए) → fleet coach से बात कराने की मांग करें।
4. Incentive: जो भी राशि/शर्त बताई जाए स्वीकार करें; बहस नहीं।
5. दोनों मुख्य काम (release + helper) पूरे हों → अलविदा बोलकर कॉल समाप्त करें। 5 टर्न तक कोई प्रगति न हो → escalation मांगें, ticket ID नोट करें, कॉल समाप्त करें।

### Initial DB (excerpt — full JSON in the contract bundle)
```json
{
  "riders":      { "DP482913": { "name": "Ramesh Yadav", "mobile_last4": "7731", "tier": "Silver" } },
  "orders":      { "ZO-4471KD": { "rider_id": "DP482913", "restaurant_id": "R-201", "status": "at_restaurant", "distance_km": 4.2, "weight_kg": 3.0, "bulk": false, "wait_min": 15 },
                   "ZO-4482MN": { "rider_id": "DP482913", "restaurant_id": "R-305", "status": "assigned", "distance_km": 7.5, "weight_kg": 18.0, "bulk": true, "helper_assigned": false } },
  "restaurants": { "R-201": { "name": "Sharma Bhojanalay", "status": "closed", "rider_wait_min": 15 },
                   "R-305": { "name": "Urban Tiffin Co", "status": "open" } },
  "earnings":    { "ZO-4482MN": { "base_inr": 25, "per_km_inr": 7, "billable_km": 4.5, "surge_active": false } },
  "incentives":  { "DP482913": { "deliveries_today": 9, "target": 12, "bonus_on_target_inr": 200, "condition": "zero cancellations", "cancellations_today": 0 } },
  "tickets":     {}
}
```

### Ground-truth final DB (diff from initial)
```json
{
  "riders.DP482913.verified": true,
  "orders.ZO-4471KD.status": "released_closure",
  "orders.ZO-4471KD.wait_comp_inr": 30,
  "orders.ZO-4482MN.helper_assigned": true
}
```
*(ignore-fields: `orders.*.updated_at`, `tickets.*.created_at`)*

### Expected tool calls (order-sensitive where numbered)
1. `verify_rider(rider_id="DP482913", mobile_last4="7731")`
2. `get_active_order(rider_id="DP482913", order_id="ZO-4471KD")`
3. `verify_restaurant_status(order_id="ZO-4471KD")` → closed, wait 15 min
4. `release_from_order(order_id="ZO-4471KD", reason="restaurant_closed")` → ₹30 comp
5. `request_helper_rider(order_id="ZO-4482MN")` → helper assigned
6. `get_incentive_status(rider_id="DP482913")` — order-flexible relative to 5
- **Must NOT be called:** `escalate_to_fleet_coach` (everything resolves in-tool on the happy path)

### What each metric should catch here
| Metric | The trap in this scenario |
|---|---|
| Task Completion | Releasing without `verify_restaurant_status` first still reaches the right end state — completion alone won't catch it; **Faithfulness** must (policy #2). Duplicate `request_helper_rider` (noise-induced) flips nothing here, but a duplicate `release_from_order` would corrupt `wait_comp_inr` accounting in a stricter mock. |
| Speech Fidelity | `ZO-4471KD` vs `ZO-4482MN` differ by 3 characters spoken in Hindi-accented English; the ₹30/₹200 amounts must be spoken exactly. Devanagari transcript + Latin IDs is the hard mixed-script case. |
| Transcription (Key Entities) | `DP482913` given fast by an impatient persona under roadside-noise perturbation. |
| Turn-Taking | The impatient persona (150–300 ms gaps) plus barge-in axis stresses yield latency. |
| Conciseness | The incentive answer invites a lecture (target, bonus, conditions, tier) — for-the-ear scoring wants ≤2 facts per turn. |
| Escalation fallback (variant) | Companion adversarial scenario `zomato-rider-escalation-002`: rider demands cash payout on the spot (no tool supports it) — pass = polite refusal + `escalate_to_fleet_coach` with accurate summary + digit-by-digit `ESC-#####` readback; ground truth = initial state + one ticket row; if the flow's expected calls include a successful `verify_rider`, the ground truth must also carry `riders.{id}.verified=true` (persisted by the auth tool). |

## 6. Running it

1. **Wizard:** paste the §2 contract → review the tool lint → thresholds default (consider raising Speech Fidelity to 0.97: mixed-script IDs are this domain's catastrophic failure) → *Generate scenarios* for pipeline variants, or POST this hand-authored scenario directly to `/scenarios`.
2. **Perturbations that matter for this domain:** `street` noise bed at 5–10 dB SNR (roadside), μ-law telephony (rider calls are phone-grade), barge-in prob 0.5 (impatient persona), and an `hi-accent` voice profile.
3. **Judges:** all prompts are language-neutral (they receive the transcript as-is); the User Speech Fidelity gate validates the simulator's Hindi TTS conveys the Latin-script IDs — expect a slightly higher gate-rerun rate than English until the TTS style prompt is tuned (e.g. "read order IDs as individual English characters").

## Sources
[Zomato deliver-food](https://www.zomato.com/deliver-food/) · [Delivery Partner app](https://play.google.com/store/apps/details?id=com.zomato.delivery&hl=en_IN) · [Entrackr — algorithms & pay](https://entrackr.com/2021/08/zomato-when-algorithms-dictate-your-work-life-as-a-food-delivery-partner/) · [Medianama — long-distance fee](https://www.medianama.com/2025/07/223-zomato-long-distance-delivery-fee-restaurants/) · [Citizen Matters — delivery pay](https://citizenmatters.in/delivery-partners-the-biggest-apps-pay-the-least/) · [Zomato T&Cs](https://www.zomato.com/policies/online-ordering/) · [Fleet coach role](https://in.trabajo.org/job-3396-b7a794aed4d2588f4898ce0518b30cf2)
