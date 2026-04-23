"""
tests/test_agent.py
Unit + integration tests for the AutoStream agent.
Run: pytest tests/ -v
"""

import pytest
from unittest.mock import patch, MagicMock

from agent.intent import classify_intent, classify_intent_fast
from agent.rag import retrieve_context, get_full_context
from agent.state import AgentState, LeadInfo
from tools.lead_capture import mock_lead_capture


# ──────────────────────────────────────────────────────────────────────────────
# Intent classifier tests
# ──────────────────────────────────────────────────────────────────────────────

class TestIntentClassifier:

    def test_greeting_hi(self):
        assert classify_intent_fast("Hi there!") == "greeting"

    def test_greeting_hello(self):
        assert classify_intent_fast("Hello, I just found your product") == "greeting"

    def test_pricing_inquiry(self):
        assert classify_intent_fast("What is the pricing?") == "pricing_inquiry"

    def test_pricing_how_much(self):
        assert classify_intent_fast("How much does the Pro plan cost?") == "high_intent_lead"

    def test_pricing_generic(self):
        assert classify_intent_fast("What are your pricing options?") == "pricing_inquiry"

    def test_product_inquiry_feature(self):
        assert classify_intent_fast("Does it support 4K resolution?") == "product_inquiry"

    def test_high_intent_want_to_try(self):
        assert classify_intent_fast("I want to try the Pro plan for my channel") == "high_intent_lead"

    def test_high_intent_sign_up(self):
        assert classify_intent_fast("I'd like to sign up for AutoStream") == "high_intent_lead"

    def test_high_intent_sounds_good(self):
        assert classify_intent_fast("Sounds good, let's go!") == "high_intent_lead"

    def test_ambiguous_returns_none(self):
        # "Tell me more" has no strong keywords → fast path returns None
        result = classify_intent_fast("Tell me more about it")
        assert result is None


# ──────────────────────────────────────────────────────────────────────────────
# RAG tests
# ──────────────────────────────────────────────────────────────────────────────

class TestRAG:

    def test_pricing_context_returned(self):
        ctx = retrieve_context("What are your pricing plans?")
        assert ctx is not None
        assert "Basic Plan" in ctx
        assert "Pro Plan" in ctx
        assert "29" in ctx
        assert "79" in ctx

    def test_policy_context_returned(self):
        ctx = retrieve_context("What is the refund policy?")
        assert ctx is not None
        assert "Refund" in ctx or "refund" in ctx.lower()

    def test_greeting_returns_none(self):
        ctx = retrieve_context("Hey!")
        assert ctx is None

    def test_full_context_has_all_sections(self):
        ctx = get_full_context()
        assert "AutoStream" in ctx
        assert "Basic Plan" in ctx
        assert "Pro Plan" in ctx
        assert "Policies" in ctx


# ──────────────────────────────────────────────────────────────────────────────
# LeadInfo state tests
# ──────────────────────────────────────────────────────────────────────────────

class TestLeadInfo:

    def test_incomplete_by_default(self):
        lead = LeadInfo()
        assert not lead.is_complete

    def test_complete_when_all_fields_set(self):
        lead = LeadInfo(name="Alice", email="alice@test.com", platform="YouTube")
        assert lead.is_complete

    def test_missing_fields_all(self):
        lead = LeadInfo()
        missing = lead.missing_fields()
        assert "name" in missing
        assert "email" in missing
        # platform field present
        assert any("platform" in f for f in missing)

    def test_missing_fields_partial(self):
        lead = LeadInfo(name="Alice")
        missing = lead.missing_fields()
        assert "name" not in missing
        assert "email" in missing


# ──────────────────────────────────────────────────────────────────────────────
# Mock lead capture tests
# ──────────────────────────────────────────────────────────────────────────────

class TestMockLeadCapture:

    def test_successful_capture(self, capsys):
        result = mock_lead_capture("Alice Smith", "alice@example.com", "YouTube")
        assert result["status"] == "success"
        assert "LEAD-" in result["lead_id"]
        assert "alice@example.com" in result["message"]

        captured = capsys.readouterr()
        assert "Lead captured successfully" in captured.out

    def test_missing_field_returns_error(self):
        result = mock_lead_capture("", "alice@example.com", "YouTube")
        assert result["status"] == "error"

    def test_invalid_email_returns_error(self):
        result = mock_lead_capture("Alice", "not-an-email", "YouTube")
        assert result["status"] == "error"

    def test_lead_record_structure(self):
        result = mock_lead_capture("Bob Jones", "bob@test.io", "Instagram")
        record = result["record"]
        assert record["name"] == "Bob Jones"
        assert record["email"] == "bob@test.io"
        assert record["platform"] == "Instagram"
        assert "captured_at" in record
        assert record["source"] == "AutoStream AI Agent"


# ──────────────────────────────────────────────────────────────────────────────
# AgentState tests
# ──────────────────────────────────────────────────────────────────────────────

class TestAgentState:

    def test_initial_state(self):
        state = AgentState.initial()
        assert state["messages"] == []
        assert state["intent"] == "unknown"
        assert not state["lead_captured"]
        assert state["turn_count"] == 0
        assert not state["lead_info"].is_complete
