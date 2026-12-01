import json
import os
import time
from typing import Any

import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
SYSTEM_PROMPT = """You are a customer-support triage assistant.
Return ONLY a JSON object with exactly these keys:
category, priority, summary, suggested_response.
category: Hardware, Software, Connectivity, Account, or Other.
priority: Low, Medium, High, or Critical.
summary: one concise sentence.
suggested_response: a professional response of 2-4 sentences.
Do not invent facts; ask a clarifying question when needed.
"""

def analyze_ticket(ticket: str, model: str):
    payload = {
        "model": model,
        "system": SYSTEM_PROMPT,
        "prompt": f"Support request:\n{ticket}",
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.0},
    }
    start = time.perf_counter()
    response = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=180)
    elapsed = time.perf_counter() - start
    response.raise_for_status()
    raw = response.json()
    result: dict[str, Any] = json.loads(raw["response"])
    required = {"category", "priority", "summary", "suggested_response"}
    if set(result) != required:
        raise ValueError("Model output does not match the required JSON schema.")
    if result["category"] not in {"Hardware", "Software", "Connectivity", "Account", "Other"}:
        raise ValueError("Model returned an unsupported category.")
    if result["priority"] not in {"Low", "Medium", "High", "Critical"}:
        raise ValueError("Model returned an unsupported priority.")
    return result, raw, elapsed
