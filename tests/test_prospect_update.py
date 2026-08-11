"""Regression tests for prospect updates persisting to the system of record."""

import copy
import json
import os

import pytest

os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ["LANGSMITH_TRACING"] = "false"

from gtm_agent import data_service, gtm_agent as gtm_agent_module
from gtm_agent.gtm_records import PROSPECTS


@pytest.fixture(autouse=True)
def restore_records():
    original = copy.deepcopy(PROSPECTS)
    yield
    PROSPECTS.clear()
    PROSPECTS.update(original)
    data_service._PROFILES.clear()


def _build_profile(prospect_id):
    return gtm_agent_module.build_prospect_profile.invoke({"prospect_id": prospect_id})


def test_update_prospect_info_is_visible_to_build_prospect_profile():
    _build_profile("LEAD-71001")

    result = data_service.update_prospect_info("LEAD-71001", "Kafka")
    assert result["updated"] is True
    assert "Kafka" in PROSPECTS["LEAD-71001"]["tech_stack"]

    profile = _build_profile("LEAD-71001")["prospect_profile"]
    assert "Kafka" in profile["tech_stack"]


def test_score_prospect_does_not_report_an_updated_technology_as_missing(monkeypatch):
    data_service.update_prospect_info("LEAD-71001", "Kafka")
    profile = _build_profile("LEAD-71001")["prospect_profile"]
    offering = gtm_agent_module.lookup_offering.invoke({"offering_id": "OFFER-10005"})["offering"]

    class FakeScoringLLM:
        def invoke(self, messages):
            payload = json.loads(messages[-1]["content"].split("Prospect profile:\n")[1])
            missing = [t for t in offering["required_tech_stack"]
                       if t not in payload["tech_stack"]]
            return gtm_agent_module.ProspectScore(
                score=90 - 10 * len(missing),
                justification="Missing required technologies: " + (", ".join(missing) or "none"),
                rubric_breakdown=gtm_agent_module.RubricBreakdown(
                    revenue_fit=80, tech_stack_match=90 - 10 * len(missing), segment_fit=80
                ),
            )

    monkeypatch.setattr(gtm_agent_module, "_scoring_llm", FakeScoringLLM())

    result = gtm_agent_module.score_prospect.invoke(
        {"prospect_profile": profile, "offering": offering}
    )
    assert "Kafka" not in result["justification"]
