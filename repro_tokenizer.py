from transformers import AutoTokenizer
MODEL_NAME = "facebook/nllb-200-distilled-600M"
SRC_LANG = "ewe_Latn"
TGT_LANG = "fra_Latn"

print("Loading tokenizer...")
try:
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        src_lang=SRC_LANG,
        tgt_lang=TGT_LANG,
    )
    print("Tokenizer loaded successfully.")
except Exception as e:
    print(f"Error: {e}")
