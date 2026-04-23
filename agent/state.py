"""
agent/state.py
Typed state definition for the AutoStream LangGraph agent.
"""

from dataclasses import dataclass, field
from typing import Annotated, List, Literal, Optional
from langchain_core.messages import BaseMessage
import operator


# ── Intent literals ──────────────────────────────────────────────────────────
IntentType = Literal[
    "greeting",
    "product_inquiry",
    "pricing_inquiry",
    "high_intent_lead",
    "lead_collection",
    "off_topic",
    "unknown",
]


@dataclass
class LeadInfo:
    """Partial or complete lead details collected during the conversation."""
    name: Optional[str]     = None
    email: Optional[str]    = None
    platform: Optional[str] = None

    @property
    def is_complete(self) -> bool:
        return bool(self.name and self.email and self.platform)

    def missing_fields(self) -> List[str]:
        missing = []
        if not self.name:     missing.append("name")
        if not self.email:    missing.append("email")
        if not self.platform: missing.append("creator platform (e.g. YouTube, Instagram)")
        return missing


# ── Main graph state ──────────────────────────────────────────────────────────
class AgentState(dict):
    """
    LangGraph state object.  We subclass dict so LangGraph can
    serialise / merge it, while still providing typed attribute access.

    Keys
    ----
    messages        – full conversation history (HumanMessage / AIMessage)
    intent          – latest classified intent
    lead_info       – accumulated lead details
    lead_captured   – True once mock_lead_capture has been called
    turn_count      – number of completed turns
    """

    # Declare the schema that LangGraph uses for merge logic.
    # 'messages' uses operator.add so new messages are appended.
    __annotations__ = {
        "messages":      Annotated[List[BaseMessage], operator.add],
        "intent":        IntentType,
        "lead_info":     LeadInfo,
        "lead_captured": bool,
        "turn_count":    int,
    }

    @classmethod
    def initial(cls) -> "AgentState":
        return cls(
            messages=[],
            intent="unknown",
            lead_info=LeadInfo(),
            lead_captured=False,
            turn_count=0,
        )
