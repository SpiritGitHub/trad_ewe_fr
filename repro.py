import sys

with open("repro.log", "w") as f:
    sys.stdout = f
    sys.stderr = f
    
    from transformers import AutoModelForSeq2SeqLM
    import torch

    MODEL_NAME = "facebook/nllb-200-distilled-600M"

    print("Loading model...")
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_NAME,
            use_safetensors=True,
            low_cpu_mem_usage=False,
            _fast_init=False,
        )
        print(f"Model loaded. Device: {model.device}", flush=True)
        
        print("Moving to CPU...", flush=True)
        model.to("cpu")
        print("Moved to CPU.", flush=True)
        
        from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments
        
        print("Initializing Trainer...", flush=True)
        args = Seq2SeqTrainingArguments(output_dir="tmp_trainer")
        trainer = Seq2SeqTrainer(model=model, args=args)
        print("Trainer initialized successfully.", flush=True)

    except Exception as e:
        print(f"Error: {e}", flush=True)
        import traceback
        traceback.print_exc(file=sys.stdout)
