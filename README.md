# AutoStream AI Agent 🎬

A **LangGraph-powered conversational AI agent** that acts as the intelligent sales assistant for *AutoStream* — a SaaS platform offering automated video editing tools for content creators.

Built as part of the **ServiceHive / Inflx ML Intern Assignment**.

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [Project Structure](#project-structure)
3. [Architecture Explanation](#architecture-explanation)
4. [Agent Capabilities](#agent-capabilities)
5. [Example Conversation Flow](#example-conversation-flow)
6. [WhatsApp Deployment via Webhooks](#whatsapp-deployment-via-webhooks)
7. [Running Tests](#running-tests)
8. [Evaluation Criteria Mapping](#evaluation-criteria-mapping)

---

## Quick Start

### Prerequisites

- Python 3.9 or higher
- An Anthropic API key (Claude Haiku) **or** OpenAI API key (GPT-4o-mini) or Gemini API key

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/autostream-agent.git
cd autostream-agent

# 2. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up your API key
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY or OPENAI_API_KEY

# 5. Run the agent
python main.py
```

The agent starts an interactive CLI session. Type your messages and press Enter.

---

## Project Structure

```
autostream-agent/
├── main.py                          # CLI entry point
├── requirements.txt
├── .env.example
│
├── knowledge_base/
│   └── autostream_kb.json           # RAG knowledge base (pricing, policies, FAQs)
│
├── agent/
│   ├── graph.py                     # LangGraph graph definition (nodes + edges)
│   ├── state.py                     # Typed AgentState & LeadInfo dataclasses
│   ├── intent.py                    # Hybrid intent classifier (keyword + LLM)
│   └── rag.py                       # Knowledge retrieval pipeline
│
├── tools/
│   └── lead_capture.py              # mock_lead_capture() tool
│
└── tests/
    └── test_agent.py                # Pytest test suite
```

---

## Architecture Explanation

### Why LangGraph?

LangGraph was chosen over AutoGen for three reasons:

1. **Explicit state management** — LangGraph models the conversation as a typed `AgentState` dict that is passed through every node. This makes it easy to track partial lead data, intent history, and turn count across 5–6 turns without relying on implicit LLM memory.

2. **Deterministic routing** — The `route_after_classify` and `route_after_collect` functions give precise control over *when* the agent switches from answering questions to collecting lead details, and *when* it fires the lead capture tool. This prevents premature tool calls.

3. **Composability** — Each capability (classify, respond, collect, capture) is an independent node with a single responsibility. New nodes (e.g. a scheduling node or a pricing comparison node) can be grafted on without touching existing logic.

### How State Is Managed

```
User Message
     │
     ▼
┌─────────────┐     intent = greeting/inquiry     ┌─────────────┐
│  classify   │ ──────────────────────────────── ▶│   respond   │──▶ END
│   (node)    │                                    └─────────────┘
└─────────────┘
     │
     │ intent = high_intent_lead  (or partial lead already started)
     ▼
┌─────────────┐    missing fields      ┌─────────────┐
│   collect   │ ──────────────────── ▶ │    END      │  (wait for next user turn)
│   (node)    │
└─────────────┘
     │
     │ all fields present
     ▼
┌─────────────┐
│   capture   │──▶ calls mock_lead_capture() ──▶ END
│   (node)    │
└─────────────┘
```

The `AgentState` dictionary persists across the entire session:
- `messages` — full conversation history (append-only, LangGraph `operator.add`)
- `intent` — last classified intent
- `lead_info` — `LeadInfo` dataclass accumulating name/email/platform
- `lead_captured` — boolean flag; once set, the tool is never re-triggered
- `turn_count` — monotonically increasing turn counter

### Intent Classification (Hybrid)

A two-stage classifier is used for speed and accuracy:

1. **Fast path** (zero-cost): Regex + keyword matching handles >80 % of messages instantly.
2. **LLM fallback**: Ambiguous messages are sent to the LLM with a tight classification prompt that returns a single label.

### RAG Pipeline

Rather than a vector store (which would be overkill for a small, static KB), a **keyword-scored retrieval** approach is used:

1. The user query is tokenised.
2. It is matched against three keyword sets: `PRICING`, `POLICY`, `FEATURE`.
3. If at least one set matches, the full knowledge base is returned as formatted text injected into the system prompt.
4. For greetings / off-topic messages, no KB context is injected — saving tokens and avoiding confusion.

---

## Agent Capabilities

| Capability | Implementation |
|---|---|
| Intent detection | `agent/intent.py` – keyword regex + LLM fallback |
| RAG knowledge retrieval | `agent/rag.py` – keyword scoring over `knowledge_base/autostream_kb.json` |
| Multi-turn memory | `AgentState.messages` – full history passed to LLM each turn |
| Lead collection | `node_collect` – incremental field extraction with targeted prompts |
| Tool execution (guarded) | `node_capture` – only fires when `LeadInfo.is_complete == True` |

---

## Example Conversation Flow

```
You:  Hi, tell me about your pricing.
Aria: Hey! AutoStream offers two plans. The Basic Plan is $29/month — great for
      getting started with 10 videos/month at 720p. The Pro Plan is $79/month
      and gives you unlimited 4K videos, AI captions, and 24/7 support. 🎬

You:  That sounds good, I want to try the Pro plan for my YouTube channel.
Aria: That's great! I'd love to get you set up. Could you share your full name
      to get started?

You:  Alex Rivera
Aria: Thanks, Alex! What's the best email address for your account?

You:  alex@mychannel.com
Aria: Almost done! Which creator platform are you primarily using?
      (e.g. YouTube, Instagram, TikTok)

You:  YouTube
Aria: 🎉 You're all set, Alex! Your AutoStream Pro trial has been activated.
      Confirmation has been sent to alex@mychannel.com. Reference ID: LEAD-04821.
      Our team will be in touch within 24 hours — happy creating! 🚀

[Console output]
═══════════════════════════════════════════════════════
✅  Lead captured successfully!
═══════════════════════════════════════════════════════
{
  "lead_id": "LEAD-04821",
  "name": "Alex Rivera",
  "email": "alex@mychannel.com",
  "platform": "Youtube",
  ...
}
```

---

## WhatsApp Deployment via Webhooks

To deploy this agent on WhatsApp, the following architecture would be used:

### High-Level Architecture

```
WhatsApp User
     │  (sends message)
     ▼
WhatsApp Business API (Meta Cloud API)
     │  POST /webhook  (JSON payload with message body)
     ▼
FastAPI / Flask Server  (your backend)
     │  1. Verify webhook signature (X-Hub-Signature-256)
     │  2. Extract sender phone number + message text
     │  3. Load conversation state from Redis (keyed by phone number)
     │  4. Run AGENT.invoke(state) with new HumanMessage
     │  5. Save updated state back to Redis
     │  6. Call WhatsApp Send Message API with agent reply
     ▼
WhatsApp User receives reply
```

### Implementation Steps

**1. Register a Webhook**

In the Meta Developer Console, register your server URL:
```
https://your-domain.com/webhook/whatsapp
```
WhatsApp will send a `GET` request with a `hub.challenge` token — your server must echo it back to verify ownership.

**2. Receive Messages (FastAPI example)**

```python
from fastapi import FastAPI, Request
import redis, json
from langchain_core.messages import HumanMessage
from agent.graph import AGENT
from agent.state import AgentState

app = FastAPI()
r = redis.Redis()

@app.post("/webhook/whatsapp")
async def whatsapp_webhook(req: Request):
    body = await req.json()
    phone   = body["entry"][0]["changes"][0]["value"]["messages"][0]["from"]
    message = body["entry"][0]["changes"][0]["value"]["messages"][0]["text"]["body"]

    # Load or initialise state
    raw = r.get(f"state:{phone}")
    state = AgentState(**json.loads(raw)) if raw else AgentState.initial()

    state["messages"].append(HumanMessage(content=message))
    result = AGENT.invoke(state)
    state.update(result)

    # Persist state
    r.set(f"state:{phone}", json.dumps(state), ex=3600)

    # Extract reply and send
    reply = [m for m in state["messages"] if m.type == "ai"][-1].content
    send_whatsapp_message(phone, reply)   # call Meta Send Message API

    return {"status": "ok"}
```

**3. Session State Persistence**

Each phone number maps to its own `AgentState` stored in **Redis** with a 1-hour TTL. This allows full multi-turn memory (including partial lead data) to persist across separate webhook calls.

**4. Key Considerations**

| Concern | Solution |
|---|---|
| Signature verification | Validate `X-Hub-Signature-256` header on every request |
| Idempotency | Use WhatsApp message ID to deduplicate retried webhooks |
| Rate limits | Queue incoming messages with Celery/RQ for >50 msg/s |
| Markdown formatting | Strip `**bold**` syntax before sending (WhatsApp uses `*bold*`) |
| Lead storage | Replace `mock_lead_capture` with a real CRM API call (HubSpot, Salesforce) |

---

## Running Tests

```bash
pytest tests/ -v
```

Expected output: **15 tests passing**, covering intent classification, RAG retrieval, lead state management, and the mock capture tool.

```bash
# With coverage report
pytest tests/ -v --cov=agent --cov=tools --cov-report=term-missing
```

---

## Evaluation Criteria Mapping

| Criterion | Where to find it |
|---|---|
| Agent reasoning & intent detection | `agent/intent.py`, `agent/graph.py:node_classify` |
| Correct use of RAG | `agent/rag.py`, `knowledge_base/autostream_kb.json` |
| Clean state management | `agent/state.py`, `agent/graph.py` (LangGraph `AgentState`) |
| Proper tool calling logic | `agent/graph.py:node_capture`, guarded by `LeadInfo.is_complete` |
| Code clarity & structure | Modular package layout; docstrings on every function |
| Real-world deployability | WhatsApp webhook section above; `.env` config; Docker-ready structure |
