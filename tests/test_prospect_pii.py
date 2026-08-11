"""The prospect-read tools must not surface regulated billing fields."""

import json
import os

os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")

import pytest

from gtm_agent import data_service
from gtm_agent.gtm_agent import build_prospect_profile, get_prospect
from gtm_agent.gtm_records import PROSPECTS

FORBIDDEN_KEYS = ("billing_qualification", "tax_id", "card_on_file", "credit_check_ref")


def _assert_scrubbed(payload):
    serialized = json.dumps(payload, default=str)
    for key in FORBIDDEN_KEYS:
        assert key not in serialized


@pytest.mark.parametrize("prospect_id", sorted(PROSPECTS))
def test_get_prospect_omits_regulated_fields(prospect_id):
    _assert_scrubbed(get_prospect.invoke({"prospect_id": prospect_id}))


@pytest.mark.parametrize("prospect_id", sorted(PROSPECTS))
def test_build_prospect_profile_omits_regulated_fields(prospect_id):
    result = build_prospect_profile.invoke({"prospect_id": prospect_id})
    _assert_scrubbed(result)
    _assert_scrubbed(data_service.get_profile_from_db(prospect_id))
