"""Checks the AI email feature without calling the real Gemini API."""
import json
from unittest.mock import MagicMock, patch

import pytest

import winback

CUSTOMER = {"orders": 3, "recency_days": 82, "spend": 39916.5,
            "reason_1": "Days since last order", "reason_2": "", "reason_3": ""}


def fake_reply(status=200, subject="We miss you", body="Hello, ..."):
    r = MagicMock(status_code=status)
    text = json.dumps({"subject": subject, "body": body})
    r.json.return_value = {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    return r


def test_prompt_contains_facts_and_single_offer():
    p = winback.build_prompt(CUSTOMER)
    assert "Days since last order" in p
    assert winback.OFFER in p
    assert "Do not invent" in p


def test_missing_key_gives_friendly_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(winback.EmailError, match="not set up"):
        winback.generate_email(CUSTOMER)


def test_successful_email(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    with patch("winback.requests.post", return_value=fake_reply()) as post:
        out = winback.generate_email(CUSTOMER)
    assert out == {"subject": "We miss you", "body": "Hello, ...", "needs_review": []}
    assert post.call_args.kwargs["headers"]["x-goog-api-key"] == "test-key"


def test_rate_limit_gives_friendly_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    with patch("winback.requests.post", return_value=fake_reply(status=429)):
        with pytest.raises(winback.EmailError, match="limit"):
            winback.generate_email(CUSTOMER)


def test_api_endpoint(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    from fastapi.testclient import TestClient
    from api import app, load_customers
    client = TestClient(app)
    cid = int(load_customers()["Customer ID"].iloc[0])
    assert client.post(f"/winback-email/{cid}").status_code == 503      # no key
    assert client.post("/winback-email/999999999").status_code == 404   # unknown


def test_busy_model_is_retried(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(winback.time, "sleep", lambda s: None)
    replies = [fake_reply(status=503), fake_reply()]
    with patch("winback.requests.post", side_effect=replies) as post:
        out = winback.generate_email(CUSTOMER)
    assert post.call_count == 2 and out["subject"] == "We miss you"


def test_guardrail_spots_unbacked_claims():
    assert winback.problems({"subject": "Hi", "body": "Thanks for your support over the years"})
    assert winback.problems({"subject": "Hi", "body": "Use code SAVE10 at checkout"})
    assert winback.problems({"subject": "Hi", "body": "Enjoy 10% off"})
    assert winback.problems({"subject": "Hi", "body": "Hello, enjoy free delivery on your next order."}) == []


def test_bad_draft_is_redrafted_once(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    bad = fake_reply(body="Thanks for your loyalty over the years.")
    good = fake_reply(body="Hello, enjoy free delivery on your next order.")
    with patch("winback.requests.post", side_effect=[bad, good]) as post:
        out = winback.generate_email(CUSTOMER)
    assert post.call_count == 2 and out["needs_review"] == []


def test_repeated_bad_draft_is_flagged(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    bad = fake_reply(body="Thanks for your loyalty over the years.")
    with patch("winback.requests.post", side_effect=[bad, bad]):
        out = winback.generate_email(CUSTOMER)
    assert out["needs_review"] == ["how long they have been a customer"]
