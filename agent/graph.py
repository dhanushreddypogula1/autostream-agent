"""
agent/graph.py
LangGraph-based AutoStream Conversational Agent.
"""

import os
import re
from typing import Any
from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END

from agent.state import AgentState, LeadInfo
from agent.intent import classify_intent
from agent.rag import get_full_context, retrieve_context
from tools.lead_capture import mock_lead_capture


# ── LLM initialisation ────────────────────────────────────────────────────────

def _build_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        max_tokens=512,
        temperature=0.3,
    )

LLM = _build_llm()

# System prompt template
_SYSTEM_PROMPT = """You are Aria, the friendly AI sales assistant for AutoStream – \
an automated video editing SaaS for content creators.

Your goals:
1. Greet users warmly and answer product/pricing questions accurately using the knowledge base below.
2. Detect when a user shows buying interest and smoothly transition to collecting their details.
3. Never hallucinate features or prices. Always reference the knowledge base.
4. Be concise: 2-4 sentences per reply unless the user asks for details.

=== AutoStream Knowledge Base ===
{kb_context}
=================================
"""


# ── Helper: extract lead fields from message ──────────────────────────────────

_EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
_PLATFORM_KEYWORDS = [
    "youtube", "instagram", "tiktok", "twitter", "linkedin",
    "facebook", "twitch", "snapchat", "pinterest",
]


def _extract_lead_fields(text: str, lead: LeadInfo) -> LeadInfo:
    if not lead.email:
        m = _EMAIL_RE.search(text)
        if m:
            lead.email = m.group(0)

    if not lead.platform:
        lower = text.lower()
        for p in _PLATFORM_KEYWORDS:
            if p in lower:
                lead.platform = p.capitalize()
                break

    if not lead.name and not _EMAIL_RE.search(text):
        lower = text.lower()
        is_platform = any(p in lower for p in _PLATFORM_KEYWORDS)
        if not is_platform and 1 <= len(text.split()) <= 5:
            name_clean = re.sub(
                r"^(my name is|i'?m|i am|call me)\s+", "", text, flags=re.IGNORECASE
            ).strip(" .,!")
            if name_clean:
                lead.name = name_clean.title()

    return lead


# ── Graph nodes ───────────────────────────────────────────────────────────────

def node_classify(state: AgentState) -> dict[str, Any]:
    last_human = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        "",
    )
    intent = classify_intent(last_human, llm=LLM)
    return {"intent": intent, "turn_count": state.get("turn_count", 0) + 1}


def node_respond(state: AgentState) -> dict[str, Any]:
    system = _SYSTEM_PROMPT.format(kb_context=get_full_context())
    chat_history = [SystemMessage(content=system)] + list(state["messages"])
    reply = LLM.invoke(chat_history)
    return {"messages": [AIMessage(content=reply.content)]}


def node_collect(state: AgentState) -> dict[str, Any]:
    last_human = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        "",
    )

    lead = state.get("lead_info") or LeadInfo()
    lead = _extract_lead_fields(last_human, lead)
    missing = lead.missing_fields()

    if not missing:
        return {"lead_info": lead, "messages": []}

    if not lead.name and not lead.email and not lead.platform:
        reply_text = (
            "That's great! I'd love to get you set up. "
            "Could you share your full name to get started?"
        )
    elif not lead.name:
        reply_text = "What name should I put on your account?"
    elif not lead.email:
        reply_text = f"Thanks, {lead.name}! What's the best email address for your account?"
    else:
        reply_text = (
            "Almost done! Which creator platform are you primarily using? "
            "(e.g. YouTube, Instagram, TikTok)"
        )

    return {"lead_info": lead, "messages": [AIMessage(content=reply_text)]}


def node_capture(state: AgentState) -> dict[str, Any]:
    lead: LeadInfo = state["lead_info"]
    result = mock_lead_capture(
        name=lead.name,
        email=lead.email,
        platform=lead.platform,
    )

    if result["status"] == "success":
        reply_text = (
            f"You're all set, {lead.name}! "
            f"Your AutoStream Pro trial has been activated. "
            f"Confirmation has been sent to {lead.email}. "
            f"Reference ID: {result['lead_id']}. "
            f"Our team will be in touch within 24 hours - happy creating!"
        )
    else:
        reply_text = (
            f"Something went wrong: {result['message']}. "
            "Could you double-check your email and try again?"
        )

    return {
        "messages": [AIMessage(content=reply_text)],
        "lead_captured": result["status"] == "success",
    }


# ── Edge routing ──────────────────────────────────────────────────────────────

def route_after_classify(state: AgentState) -> str:
    intent = state.get("intent", "unknown")
    if intent == "high_intent_lead":
        return "collect"
    if not state.get("lead_captured") and state.get("lead_info") and (
        state["lead_info"].name or state["lead_info"].email or state["lead_info"].platform
    ):
        return "collect"
    return "respond"


def route_after_collect(state: AgentState) -> str:
    lead: LeadInfo = state.get("lead_info") or LeadInfo()
    if lead.is_complete:
        return "capture"
    return END


# ── Build the graph ───────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("classify", node_classify)
    graph.add_node("respond",  node_respond)
    graph.add_node("collect",  node_collect)
    graph.add_node("capture",  node_capture)

    graph.set_entry_point("classify")

    graph.add_conditional_edges(
        "classify",
        route_after_classify,
        {"respond": "respond", "collect": "collect"},
    )

    graph.add_edge("respond", END)

    graph.add_conditional_edges(
        "collect",
        route_after_collect,
        {"capture": "capture", END: END},
    )

    graph.add_edge("capture", END)

    return graph.compile()


AGENT = build_graph()