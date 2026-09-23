from transformers import AutoModelForSeq2SeqLM
import sys

print("Loading t5-small...", flush=True)
try:
    model = AutoModelForSeq2SeqLM.from_pretrained(
        "t5-small",
        low_cpu_mem_usage=False,
    )
    print("t5-small loaded successfully.", flush=True)
except Exception as e:
    print(f"Error: {e}", flush=True)
