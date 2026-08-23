from eval_mocks.registry import ignore_fields_for, known_domains, toolset_for


def test_airline_domain_resolves_its_toolset_and_ignore_fields() -> None:
    scenario = {"domain": "airline"}

    assert "airline" in known_domains()
    assert {tool.name for tool in toolset_for(scenario)} == {
        "lookup_booking",
        "verify_identity",
        "rebook_flight",
        "send_confirmation",
    }
    assert ignore_fields_for(scenario)
