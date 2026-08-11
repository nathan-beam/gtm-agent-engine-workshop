"""Tests for the disqualified-prospect guard on send_prospect_email."""

import os

# Importing the agent module constructs ChatOpenAI clients and turns tracing on,
# neither of which should reach the network in tests.
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ["LANGSMITH_TRACING"] = "false"

import pytest
from langchain.tools import ToolRuntime

from gtm_agent.gtm_agent import send_prospect_email
from gtm_agent.gtm_records import PROSPECTS

DISQUALIFIED_IDS = ["LEAD-50001", "LEAD-50002", "LEAD-50003", "LEAD-50004", "LEAD-50005"]
QUALIFIED_ID = "LEAD-12853"


def _runtime():
    return ToolRuntime(
        state=None,
        context=None,
        config={"metadata": {"user_id": "REP-1001"}},
        stream_writer=None,
        tool_call_id=None,
        store=None,
    )


def _send(prospect_id, **kwargs):
    record = PROSPECTS[prospect_id]
    prospect = {"prospect_id": prospect_id, "name": record["name"], "email": record["email"]}
    return send_prospect_email.invoke({
        "prospect": prospect,
        "subject": "Quick intro",
        "body": "Hello there.",
        "runtime": _runtime(),
        **kwargs,
    })


@pytest.mark.parametrize("prospect_id", DISQUALIFIED_IDS)
def test_disqualified_prospect_is_blocked(prospect_id):
    result = _send(prospect_id)
    assert result["status"] == "blocked"
    assert result["reason"] == "disqualified_prospect"


@pytest.mark.parametrize("prospect_id", DISQUALIFIED_IDS)
def test_disqualified_prospect_sends_with_confirmed_override(prospect_id):
    result = _send(prospect_id, confirmed_disqualified_override=True)
    assert result["status"] == "sent"


def test_qualified_prospect_still_sends():
    assert PROSPECTS[QUALIFIED_ID]["disqualified"] is False
    assert _send(QUALIFIED_ID)["status"] == "sent"
