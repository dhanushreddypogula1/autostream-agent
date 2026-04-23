"""
agent/rag.py
Simple RAG (Retrieval-Augmented Generation) pipeline.
Loads the AutoStream knowledge base and formats relevant context
for the LLM based on keyword matching and topic scoring.
"""

import json
import re
from pathlib import Path
from typing import Optional


KB_PATH = Path(__file__).parent.parent / "knowledge_base" / "autostream_kb.json"


def _load_kb() -> dict:
    with open(KB_PATH, "r") as f:
        return json.load(f)


def _flatten_kb_to_text(kb: dict) -> str:
    """Convert the full KB to a readable text block."""
    lines = []

    lines.append(f"# {kb['company']} – {kb['tagline']}\n")

    lines.append("## Pricing Plans\n")
    for plan in kb["plans"]:
        lines.append(f"### {plan['name']} – ${plan['price_monthly']}/month")
        lines.append(f"Best for: {plan['ideal_for']}")
        lines.append("Features:")
        for feat in plan["features"]:
            lines.append(f"  - {feat}")
        lines.append("")

    lines.append("## Company Policies\n")
    for policy in kb["policies"]:
        lines.append(f"**{policy['topic']}:** {policy['detail']}")
    lines.append("")

    lines.append("## FAQs\n")
    for faq in kb["faqs"]:
        lines.append(f"Q: {faq['question']}")
        lines.append(f"A: {faq['answer']}")
        lines.append("")

    return "\n".join(lines)


# Score tokens: how many KB keywords appear in the user query
_PRICING_KEYWORDS   = {"price", "pricing", "cost", "plan", "basic", "pro", "month",
                        "dollar", "cheap", "expensive", "fee", "subscription", "pay"}
_POLICY_KEYWORDS    = {"refund", "cancel", "support", "trial", "upgrade", "downgrade",
                        "policy", "billing", "access"}
_FEATURE_KEYWORDS   = {"feature", "4k", "resolution", "caption", "video", "edit",
                        "template", "publish", "team", "mobile", "unlimited"}


def retrieve_context(query: str) -> Optional[str]:
    """
    Return relevant KB context for a given user query.
    Returns None when the query is clearly off-topic (e.g. pure greeting).
    """
    tokens = set(re.findall(r"\w+", query.lower()))

    pricing_hit  = bool(tokens & _PRICING_KEYWORDS)
    policy_hit   = bool(tokens & _POLICY_KEYWORDS)
    feature_hit  = bool(tokens & _FEATURE_KEYWORDS)

    if not (pricing_hit or policy_hit or feature_hit):
        return None  # Greeting / chit-chat – no context needed

    kb = _load_kb()
    return _flatten_kb_to_text(kb)


def get_full_context() -> str:
    """Return complete KB as formatted text (used in system prompt)."""
    return _flatten_kb_to_text(_load_kb())
