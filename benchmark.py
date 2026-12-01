import time
from statistics import mean
import pandas as pd
from app_core import analyze_ticket

TEST_CASES = [
    {"ticket": "My laptop gets extremely hot and powers off during video rendering.",
     "category": "Hardware", "priority": "High"},
    {"ticket": "The application crashes every time I export a PDF.",
     "category": "Software", "priority": "Medium"},
    {"ticket": "I cannot connect to the company VPN from home.",
     "category": "Connectivity", "priority": "High"},
    {"ticket": "I forgot my password and the reset email never arrives.",
     "category": "Account", "priority": "Medium"},
    {"ticket": "The monitor has a cracked screen after delivery.",
     "category": "Hardware", "priority": "High"},
    {"ticket": "Could you explain whether the product supports dark mode?",
     "category": "Other", "priority": "Low"},
]

def run_benchmark(model: str):
    rows = []
    for case in TEST_CASES:
        start = time.perf_counter()
        try:
            result, raw, elapsed = analyze_ticket(case["ticket"], model)
            valid = True
            category_ok = result["category"] == case["category"]
            priority_ok = result["priority"] == case["priority"]
            rows.append({
                "Expected category": case["category"],
                "Predicted category": result["category"],
                "Expected priority": case["priority"],
                "Predicted priority": result["priority"],
                "Valid JSON": valid,
                "Latency (s)": round(elapsed, 2),
                "Category correct": category_ok,
                "Priority correct": priority_ok,
            })
        except Exception as exc:
            rows.append({
                "Expected category": case["category"],
                "Predicted category": "ERROR",
                "Expected priority": case["priority"],
                "Predicted priority": "ERROR",
                "Valid JSON": False,
                "Latency (s)": round(time.perf_counter() - start, 2),
                "Category correct": False,
                "Priority correct": False,
                "Error": str(exc),
            })
    df = pd.DataFrame(rows)
    summary = {
        "category_accuracy": float(df["Category correct"].mean()),
        "priority_accuracy": float(df["Priority correct"].mean()),
        "valid_json_rate": float(df["Valid JSON"].mean()),
        "mean_latency_s": float(df["Latency (s)"].mean()),
    }
    return summary, df
