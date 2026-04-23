"""
main.py
CLI entrypoint for the AutoStream AI Agent.
Run: python main.py
"""

import os
import sys

from langchain_core.messages import HumanMessage

from agent.graph import AGENT
from agent.state import AgentState


BANNER = """
╔══════════════════════════════════════════════════════╗
║          AutoStream AI Assistant  🎬                ║
║   Automated video editing for content creators      ║
╚══════════════════════════════════════════════════════╝
Type 'quit' or 'exit' to end the session.
"""


def run_cli():
    print(BANNER)

    # Initialise persistent state
    state = AgentState.initial()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye! 👋")
            break

        if not user_input:
            continue

        if user_input.lower() in {"quit", "exit", "bye"}:
            print("Aria: Thanks for chatting! Have a great day! 👋")
            break

        # Append user message to state
        state["messages"].append(HumanMessage(content=user_input))

        # Run one turn through the graph
        result = AGENT.invoke(state)

        # Merge returned state
        state.update(result)

        # Print latest AI reply
        ai_messages = [m for m in state["messages"] if hasattr(m, "type") and m.type == "ai"]
        if ai_messages:
            latest = ai_messages[-1].content
            print(f"\nAria: {latest}\n")

        # Stop if lead was captured
        if state.get("lead_captured"):
            print("─" * 55)
            print("Lead has been captured. Session complete!")
            break


if __name__ == "__main__":
    # Quick env check
    if not os.getenv("ANTHROPIC_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        print("⚠️  Warning: No API key found.")
        print("   Set ANTHROPIC_API_KEY or OPENAI_API_KEY before running.\n")
        sys.exit(1)

    run_cli()
