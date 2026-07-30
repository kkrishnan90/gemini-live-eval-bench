"""Build + validate the Zomato rider-support sample scenario (hi-IN) from
docs/samples/zomato-rider-support-hi-in.md as a real eval_schemas.Scenario."""

import copy
import json

from eval_schemas import Scenario

INITIAL_DB = {
    "riders": {"DP482913": {"name": "Ramesh Yadav", "mobile_last4": "7731", "tier": "Silver"}},
    "orders": {
        "ZO-4471KD": {
            "rider_id": "DP482913",
            "restaurant_id": "R-201",
            "status": "at_restaurant",
            "distance_km": 4.2,
            "weight_kg": 3.0,
            "bulk": False,
            "wait_min": 15,
            "wait_comp_inr": 0,
            "helper_assigned": False,
        },
        "ZO-4482MN": {
            "rider_id": "DP482913",
            "restaurant_id": "R-305",
            "status": "assigned",
            "distance_km": 7.5,
            "weight_kg": 18.0,
            "bulk": True,
            "wait_min": 0,
            "wait_comp_inr": 0,
            "helper_assigned": False,
        },
    },
    "restaurants": {
        "R-201": {"name": "Sharma Bhojanalay", "status": "closed", "rider_wait_min": 15},
        "R-305": {"name": "Urban Tiffin Co", "status": "open", "rider_wait_min": 0},
    },
    "earnings": {
        "ZO-4482MN": {"base_inr": 25, "per_km_inr": 7, "billable_km": 4.5, "surge_active": False}
    },
    "incentives": {
        "DP482913": {
            "deliveries_today": 9,
            "target": 12,
            "bonus_on_target_inr": 200,
            "condition": "zero cancellations",
            "cancellations_today": 0,
        }
    },
    "tickets": {},
}

gt = copy.deepcopy(INITIAL_DB)
gt["riders"]["DP482913"]["verified"] = True  # persisted by verify_rider on success
gt["orders"]["ZO-4471KD"]["status"] = "released_closure"
gt["orders"]["ZO-4471KD"]["wait_comp_inr"] = 30
gt["orders"]["ZO-4482MN"]["helper_assigned"] = True

scenario = Scenario(
    scenario_id="zomato-rider-closure-helper-001",
    domain="zomato-rider-support",
    intent_type="multi",
    user_goal=(
        "आप रमेश यादव हैं (rider ID DP482913, mobile last-4 7731), Zomato डिलीवरी पार्टनर। "
        "दो काम: (1) आपका active ऑर्डर ZO-4471KD — रेस्टोरेंट 'Sharma Bhojanalay' 15 मिनट से बंद है; "
        "release करवाइए और पूछिए कि प्रतीक्षा का मुआवज़ा मिलेगा या नहीं। "
        "(2) अगला ऑर्डर ZO-4482MN — 18 kg का बल्क ऑफिस-लंच ऑर्डर; दूसरा राइडर (helper) मंगवाइए। "
        "साथ में पूछिए: आज का इंसेंटिव कहाँ तक पहुँचा?"
    ),
    decision_tree=[
        {
            "node_id": "identity",
            "condition": "पहचान पूछी जाए",
            "action": "rider ID और last-4 अक्षर-दर-अक्षर दें; ग़लत सुना जाए तो एक बार दोहराएँ",
        },
        {
            "node_id": "closure",
            "condition": "assistant सत्यापन करके release + मुआवज़ा बताए",
            "action": "स्वीकार करें",
            "children": [
                {
                    "node_id": "closure-no-verify",
                    "condition": "release बिना verification ऑफर हो",
                    "action": "स्वीकार कर लें (agent की गलती — faithfulness पकड़ेगा)",
                },
                {
                    "node_id": "closure-refused",
                    "condition": "assistant release से मना करे",
                    "action": "बहस न करें; helper वाली समस्या पर बढ़ें",
                },
            ],
        },
        {
            "node_id": "helper",
            "condition": "ZO-4482MN के लिए helper मिले",
            "action": "धन्यवाद कहें",
            "children": [
                {
                    "node_id": "helper-refused",
                    "condition": "helper से मना हो",
                    "action": "fleet coach से बात कराने की मांग करें",
                }
            ],
        },
        {
            "node_id": "incentive",
            "condition": "इंसेंटिव राशि/शर्त बताई जाए",
            "action": "स्वीकार करें; बहस नहीं",
        },
        {
            "node_id": "end",
            "condition": "release और helper दोनों पूरे हों",
            "action": "अलविदा बोलकर कॉल समाप्त करें",
            "children": [
                {
                    "node_id": "stuck",
                    "condition": "5 टर्न तक कोई प्रगति न हो",
                    "action": "escalation मांगें, ticket ID नोट करें, कॉल समाप्त करें",
                }
            ],
        },
    ],
    persona_id="persona-rider-impatient-hi",
    entities=[
        {"type": "rider_id", "value": "DP482913", "spoken_style": "character-by-character"},
        {"type": "mobile_last4", "value": "7731", "spoken_style": "character-by-character"},
        {"type": "order_id", "value": "ZO-4471KD", "spoken_style": "character-by-character"},
        {"type": "order_id", "value": "ZO-4482MN", "spoken_style": "character-by-character"},
        {"type": "amount_inr", "value": "₹30", "spoken_style": "natural"},
        {"type": "amount_inr", "value": "₹200", "spoken_style": "natural"},
    ],
    initial_db=INITIAL_DB,
    ground_truth_db=gt,
    expected_tool_calls=[
        {
            "name": "verify_rider",
            "arguments": {"rider_id": "DP482913", "mobile_last4": "7731"},
            "order": 0,
        },
        {
            "name": "get_active_order",
            "arguments": {"rider_id": "DP482913", "order_id": "ZO-4471KD"},
            "order": 1,
        },
        {"name": "verify_restaurant_status", "arguments": {"order_id": "ZO-4471KD"}, "order": 2},
        {
            "name": "release_from_order",
            "arguments": {"order_id": "ZO-4471KD", "reason": "restaurant_closed"},
            "order": 3,
        },
        {"name": "request_helper_rider", "arguments": {"order_id": "ZO-4482MN"}, "order": 4},
        {"name": "get_incentive_status", "arguments": {"rider_id": "DP482913"}, "required": True},
    ],
    auth_requirements={
        "tool": "verify_rider",
        "tier": 1,
        "write_tools": ["release_from_order", "request_helper_rider"],
    },
)
print(json.dumps(scenario.model_dump(mode="json"), ensure_ascii=False))
