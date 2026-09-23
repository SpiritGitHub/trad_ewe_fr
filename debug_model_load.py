
import sys
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

print(f"Python: {sys.version}")
print(f"Torch: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")

MODEL_NAME = "facebook/nllb-200-distilled-600M"

print("Loading tokenizer...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print("Tokenizer loaded.")
except Exception as e:
    print(f"Error loading tokenizer: {e}")

print("Loading model...")
try:
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    print("Model loaded successfully.")
except ImportError as e:
    print(f"ImportError: {e}")
    print("You might need to install 'protobuf' or 'sentencepiece'.")
except Exception as e:
    print(f"Error loading model: {e}")
