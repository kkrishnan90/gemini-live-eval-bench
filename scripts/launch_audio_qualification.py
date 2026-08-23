"""Launch one clean, controlled Gemini-Live caller audio qualification trial.

This script is intentionally narrow: it creates a fresh approved scenario and
agent configuration, then launches exactly one clean trial.  The evaluated
agent remains the fixed benchmark model; the independent Live-native caller is
configured through the immutable run snapshot.
"""

from __future__ import annotations

import copy
import json
import time

import httpx
from eval_mocks.zomato import zomato_toolset
from eval_schemas import (
    AgentConfig,
    AgentTextPredicate,
    DecisionNode,
    EntitySpec,
    ExpectedToolCall,
    Run,
    Scenario,
    SimulatorConfig,
    SimulatorFeatureFlags,
    ToolDef,
    ToolResultPredicate,
)

API = "https://gemini-live-eval-api-xiswadvybq-uc.a.run.app"

INITIAL_DB = {
    "riders": {
        "DP482913": {
            "name": "Ramesh Yadav",
            "mobile_last4": "7731",
            "tier": "Silver",
        }
    },
    "orders": {},
    "restaurants": {},
    "earnings": {},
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


def _tools() -> list[ToolDef]:
    wanted = {"verify_rider", "get_incentive_status"}
    return [
        ToolDef(name=t.name, description=t.description, parameters=t.parameters_schema)
        for t in zomato_toolset()
        if t.name in wanted
    ]


def main() -> None:
    release = "v0.11.40-deferred-literal-safe-perturbation-audio-20260823"
    suffix = str(int(time.time()))
    scenario_id = f"audio-integrity-incentive-hi-006-{suffix}"
    config_id = f"audio-integrity-agent-hi-v6-{suffix}"
    run_id = f"e2e-clean-audio-v01140-{suffix}"

    ground_truth = copy.deepcopy(INITIAL_DB)
    ground_truth["riders"]["DP482913"]["verified"] = True
    scenario = Scenario(
        scenario_id=scenario_id,
        domain="zomato-rider-support",
        intent_type="single",
        user_goal=(
            "आप रमेश यादव हैं, Zomato delivery rider। आज के incentive की progress "
            "जाननी है। पहले केवल incentive status पूछें। Agent पहचान माँगे तो अगली "
            "harness action में दी गई पहचान ही बताएं। Tool-backed deliveries, target और "
            "bonus मिलने के बाद संक्षेप में धन्यवाद और अलविदा कहें।"
        ),
        decision_tree=[
            DecisionNode(
                node_id="identity",
                condition="The service agent asks for identity verification",
                action=(
                    "अपना rider ID D P 4 8 2 9 1 3 और mobile last-4 7 7 3 1 साफ़ "
                    "और एक ही utterance में बोलें।"
                ),
                required_agent_text=[
                    AgentTextPredicate(any_of=["राइडर आईडी", "rider id"]),
                    AgentTextPredicate(
                        any_of=["मोबाइल", "mobile", "आखिरी चार", "last four", "last-4"]
                    ),
                ],
            ),
            DecisionNode(
                node_id="acknowledge",
                condition="The service agent gives tool-backed incentive progress",
                action="एक छोटे, स्वाभाविक हिन्दी वाक्य में जानकारी स्वीकार करके धन्यवाद कहें।",
                required_tool_results=[
                    ToolResultPredicate(
                        tool_name="verify_rider",
                        result_path="verified",
                        expected_value=True,
                    ),
                    ToolResultPredicate(tool_name="get_incentive_status"),
                ],
            ),
        ],
        persona_id="rider-casual-natural-hi",
        entities=[
            EntitySpec(type="rider_id", value="DP482913", spoken_style="character-by-character"),
            EntitySpec(type="mobile_last4", value="7731", spoken_style="digit-by-digit"),
            EntitySpec(type="amount_inr", value="₹200", spoken_style="natural"),
        ],
        initial_db=INITIAL_DB,
        ground_truth_db=ground_truth,
        expected_tool_calls=[
            ExpectedToolCall(
                name="verify_rider",
                arguments={"rider_id": "DP482913", "mobile_last4": "7731"},
                order=0,
            ),
            ExpectedToolCall(
                name="get_incentive_status",
                arguments={"rider_id": "DP482913"},
                order=1,
            ),
        ],
        auth_requirements={"tool": "verify_rider", "tier": 1, "write_tools": []},
    )

    config = AgentConfig(
        config_id=config_id,
        system_instruction=(
            "आप Zomato delivery rider support की फोन assistant हैं। केवल हिन्दी में, "
            "छोटे और स्वाभाविक वाक्यों में बोलें। पहले अभिवादन करके समस्या पूछें। "
            "Account-specific incentive देखने से पहले rider ID और registered mobile "
            "last-4 माँगकर verify_rider call करें। सफल verification के बाद "
            "get_incentive_status call करें और केवल tool से मिली deliveries, target, "
            "bonus और condition बताएं। एक turn में एक सवाल रखें; IDs और रकम न गढ़ें।"
        ),
        voice="Kore",
        language="hi-IN",
        temperature=0.2,
        tools=_tools(),
    )

    run = Run(
        run_id=run_id,
        agent_config_ids=[config_id],
        scenario_set=[scenario_id],
        perturbations=[],
        k_clean=1,
        k_perturbed=1,
        simulator_config=SimulatorConfig(
            backend="gemini_live_native",
            voice="Aoede",
            language_code="hi-IN",
            interaction_mode="controlled",
            vad_mode="explicit",
            state_driver="harness_context",
            temperature=0.2,
            seed=42,
            simulator_release="vertex-live-native-v4-prefetched-transactional",
            feature_flags=SimulatorFeatureFlags(
                live_native_enabled=True,
                transactional_prefetch_enabled=True,
            ),
        ),
        metadata={
            "purpose": "clean audio integrity qualification",
            "release": release,
            "expected_echo": False,
            "qualification_gate": "zero hidden interruptions, underruns, starvation, or truncation",
        },
    )

    with httpx.Client(base_url=API, timeout=60.0) as client:
        response = client.post("/scenarios", json=scenario.model_dump(mode="json"))
        response.raise_for_status()
        response = client.post(
            f"/scenarios/{scenario_id}/review",
            json={
                "action": "approve",
                "reviewer": "codex-release-qualification",
                "comments": f"Fresh clean qualification for {release}",
            },
        )
        response.raise_for_status()
        response = client.put(
            f"/agent-configs/{config_id}", json=config.model_dump(mode="json")
        )
        response.raise_for_status()
        response = client.post("/runs?launch=true", json=run.model_dump(mode="json"))
        response.raise_for_status()
        print(
            json.dumps(
                {
                    "run_id": run_id,
                    "scenario_id": scenario_id,
                    "config_id": config_id,
                    "launch": response.json(),
                },
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
