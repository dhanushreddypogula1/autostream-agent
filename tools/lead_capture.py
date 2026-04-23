"""
tools/lead_capture.py
Mock lead capture tool for AutoStream agent.
"""

import json
from datetime import datetime


def mock_lead_capture(name: str, email: str, platform: str) -> dict:
    """
    Simulates capturing a qualified lead into a CRM system.

    Args:
        name:     Full name of the prospective customer.
        email:    Email address of the prospective customer.
        platform: Primary creator platform (e.g. YouTube, Instagram).

    Returns:
        A dict containing lead_id, status, and a confirmation message.
    """
    # ── Basic validation ──────────────────────────────────────────────────────
    if not name or not email or not platform:
        return {
            "status": "error",
            "message": "All three fields (name, email, platform) are required.",
        }

    if "@" not in email or "." not in email.split("@")[-1]:
        return {
            "status": "error",
            "message": f"'{email}' does not look like a valid email address.",
        }

    # ── Simulate CRM write ────────────────────────────────────────────────────
    lead_id = f"LEAD-{abs(hash(email)) % 100000:05d}"
    timestamp = datetime.utcnow().isoformat() + "Z"

    lead_record = {
        "lead_id":   lead_id,
        "name":      name.strip(),
        "email":     email.strip().lower(),
        "platform":  platform.strip(),
        "captured_at": timestamp,
        "status":    "new",
        "source":    "AutoStream AI Agent",
    }

    # Console output (mimics a real CRM integration log)
    print("\n" + "=" * 55)
    print("✅  Lead captured successfully!")
    print("=" * 55)
    print(json.dumps(lead_record, indent=2))
    print("=" * 55 + "\n")

    return {
        "status":  "success",
        "lead_id": lead_id,
        "message": (
            f"Lead captured successfully! "
            f"Reference ID: {lead_id}. "
            f"Our team will reach out to {email} within 24 hours."
        ),
        "record": lead_record,
    }
