import json
import os
import time
from statistics import mean
from typing import Any

import pandas as pd
import requests
import streamlit as st

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

SYSTEM_PROMPT = """You are a customer-support triage assistant.
Analyze the support request and return ONLY a valid JSON object with exactly these keys:
category, priority, summary, suggested_response.
category must be one of: Hardware, Software, Connectivity, Account, Other.
priority must be one of: Low, Medium, High, Critical.
summary must be one concise sentence.
suggested_response must be a helpful, professional response of 2-4 sentences.
Do not invent facts. If information is missing, ask a clarifying question.
"""

from app_core import analyze_ticket as call_ollama

st.set_page_config(page_title="AI Support Assistant", page_icon="🤖", layout="wide")
st.title("AI Support Assistant")
st.caption("Local LLM demonstration · Ticket triage and response drafting")

with st.sidebar:
    st.header("Configuration")
    model = st.text_input("Ollama model", value=DEFAULT_MODEL)
    st.caption(f"Ollama endpoint: {OLLAMA_URL}")
    st.markdown("The model runs locally through Ollama. No ticket text is sent to a cloud AI provider.")
    if st.button("Check Ollama connection"):
        try:
            r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
            r.raise_for_status()
            names = [m.get("name", "") for m in r.json().get("models", [])]
            st.success("Ollama is reachable.")
            st.write("Installed models:", ", ".join(names) if names else "No models found.")
        except Exception as exc:
            st.error(f"Cannot reach Ollama: {exc}")

st.subheader("Analyze a support request")
examples = {
    "Overheating laptop": "My laptop overheats and shuts down after a few minutes when I run AI models locally.",
    "Wi-Fi connection": "Since yesterday, my laptop disconnects from the office Wi-Fi every ten minutes. Other devices seem fine.",
    "Account access": "I cannot sign in after resetting my password. The website says my account is locked.",
}
chosen = st.selectbox("Load an example", ["Custom request", *examples.keys()])
default_text = examples.get(chosen, "")
ticket = st.text_area("Customer message", value=default_text, height=140,
                      placeholder="Describe the customer's issue...")
run = st.button("Analyze request", type="primary", disabled=not ticket.strip())

if run:
    try:
        with st.spinner("Running local inference..."):
            result, raw, elapsed = call_ollama(ticket.strip(), model)
        st.subheader("Triage result")
        c1, c2 = st.columns(2)
        c1.metric("Category", result["category"])
        c2.metric("Priority", result["priority"])
        st.markdown("**Summary**")
        st.write(result["summary"])
        st.markdown("**Suggested response**")
        st.info(result["suggested_response"])
        st.subheader("Performance")
        p1, p2, p3 = st.columns(3)
        p1.metric("End-to-end latency", f"{elapsed:.2f} s")
        eval_count = raw.get("eval_count")
        eval_duration = raw.get("eval_duration")
        tok_s = (eval_count / (eval_duration / 1e9)) if eval_count and eval_duration else None
        p2.metric("Generated tokens", str(eval_count) if eval_count is not None else "N/A")
        p3.metric("Generation speed", f"{tok_s:.1f} tok/s" if tok_s else "N/A")
        st.caption("Latency includes the HTTP request and model response. First-run model loading may increase latency.")
        with st.expander("Raw structured output"):
            st.json(result)
    except requests.exceptions.ConnectionError:
        st.error("Ollama is not reachable. Start Ollama and verify that the model has been pulled.")
    except requests.exceptions.Timeout:
        st.error("The request timed out. Try a smaller model or increase available resources.")
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")

st.divider()
st.subheader("Evaluate the model")
st.write("Run a small labelled test set and compare the model's classifications with expected labels.")
if st.button("Run benchmark"):
    try:
        from benchmark import run_benchmark
        with st.spinner("Evaluating test cases..."):
            summary, details = run_benchmark(model)
        st.dataframe(details, use_container_width=True)
        a, b, c, d = st.columns(4)
        a.metric("Category accuracy", f"{summary['category_accuracy']:.0%}")
        b.metric("Priority accuracy", f"{summary['priority_accuracy']:.0%}")
        c.metric("Valid JSON", f"{summary['valid_json_rate']:.0%}")
        d.metric("Mean latency", f"{summary['mean_latency_s']:.2f} s")
        st.caption("This is a small illustrative test set, not a statistically representative evaluation.")
    except Exception as exc:
        st.error(f"Benchmark failed: {exc}")
