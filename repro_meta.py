import sys
# Mock accelerate to disable it
sys.modules["accelerate"] = None

from transformers import AutoModelForSeq2SeqLM

MODEL_NAME = "facebook/nllb-200-distilled-600M"

print("Loading model with accelerate disabled...", flush=True)
try:
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        use_safetensors=True,
    )
    print(f"Model loaded. Device: {model.device}", flush=True)
    if model.device.type == "meta":
        print("Model is on meta device.", flush=True)
    else:
        print("Model is NOT on meta device.", flush=True)
        
except Exception as e:
    print(f"Error: {e}", flush=True)
