"""
agent/intent.py
Keyword + LLM hybrid intent classifier.
Fast path: regex/keyword matching for obvious cases.
Slow path: LLM call for ambiguous messages.
"""

import re
from agent.state import IntentType

# ── Keyword sets ──────────────────────────────────────────────────────────────
_GREETING_RE  = re.compile(
    r"^\s*(hi|hello|hey|howdy|good\s*(morning|afternoon|evening)|what'?s\s+up|sup)\b",
    re.IGNORECASE,
)
_HIGH_INTENT_KEYWORDS = {
    "sign up", "signup", "subscribe", "get started", "try", "purchase", "buy",
    "want to", "ready", "let's go", "sounds good", "i'm in", "i am in",
    "interested", "enroll", "register", "upgrade", "start my", "start the",
    "pro plan", "basic plan",
}
_PRICING_KEYWORDS = {
    "price", "pricing", "cost", "plan", "how much", "fee",
    "subscription", "monthly", "per month", "dollar", "cheap",
}
_PRODUCT_KEYWORDS = {
    "feature", "4k", "caption", "resolution", "video", "edit",
    "template", "support", "refund", "cancel", "trial", "platform",
    "mobile", "team", "publish", "youtube", "instagram", "tiktok",
}


def classify_intent_fast(text: str) -> IntentType | None:
    """
    Rule-based fast path.  Returns None if uncertain (needs LLM).
    """
    lower = text.lower()

    if _GREETING_RE.match(lower) and len(text.split()) <= 6:
        return "greeting"

    # Check pricing first — a pure "how much does X cost?" is a pricing inquiry,
    # not necessarily high-intent even if it mentions a plan name.
    price_hit = any(kw in lower for kw in _PRICING_KEYWORDS)
    intent_hit = any(kw in lower for kw in _HIGH_INTENT_KEYWORDS)

    if price_hit and not intent_hit:
        return "pricing_inquiry"

    if intent_hit:
        return "high_intent_lead"

    if price_hit:   # price + intent keywords together → high intent
        return "high_intent_lead"

    for kw in _PRODUCT_KEYWORDS:
        if kw in lower:
            return "product_inquiry"

    return None   # ambiguous


def classify_intent_llm(text: str, llm) -> IntentType:
    """
    LLM fallback classifier.  Asks the model to return a single label.
    """
    prompt = f"""Classify the following user message into EXACTLY one of these intent labels:
- greeting
- pricing_inquiry
- product_inquiry
- high_intent_lead
- off_topic

Message: "{text}"

Respond with ONLY the label, nothing else."""

    result = llm.invoke(prompt)
    label = result.content.strip().lower()

    valid: list[IntentType] = [
        "greeting", "pricing_inquiry", "product_inquiry",
        "high_intent_lead", "off_topic",
    ]
    return label if label in valid else "unknown"   # type: ignore[return-value]


def classify_intent(text: str, llm=None) -> IntentType:
    """
    Unified entry-point: fast path first, LLM fallback if needed.
    """
    fast = classify_intent_fast(text)
    if fast is not None:
        return fast
    if llm is not None:
        return classify_intent_llm(text, llm)
    return "unknown"
