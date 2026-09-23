import sys
# Open with buffering=1 for line buffering
log_file = open("train.log", "w", buffering=1)
sys.stdout = log_file
sys.stderr = log_file

import os
from pathlib import Path

# Allow running this file directly: `python scripts/train_translation.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets import load_from_disk
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
    TrainerCallback,
)
import evaluate
import numpy as np
import torch

from modules.logging_utils import log_training_metrics, log_evaluation_results

# Configuration
DATASET_PATH = "data/processed_dataset_translation"
MODEL_NAME = "facebook/nllb-200-distilled-600M" 
OUTPUT_DIR = "models/translation_ewe_fr"
SRC_LANG = "ewe_Latn" # NLLB code for Ewe
TGT_LANG = "fra_Latn" # NLLB code for French

def train_translation():
    # Create output directory if it doesn't exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("Loading dataset...")
    try:
        dataset = load_from_disk(DATASET_PATH)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    print("Loading model and tokenizer...")
    # Configure NLLB tokenizer with explicit source and target languages
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        src_lang=SRC_LANG,
        tgt_lang=TGT_LANG,
    )
    # Ensure language codes are set for text_target handling
    tokenizer.src_lang = SRC_LANG
    tokenizer.tgt_lang = TGT_LANG
    print("Tokenizer loaded.")
    # Load the model; with transformers<2025 versions this will not enforce
    # the torch>=2.6 constraint and will materialize weights normally.
    print("Loading model...")
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        use_safetensors=True,
        low_cpu_mem_usage=False,
    )
    print("Model loaded. Moving to CPU...")
    # Manually ensure model is on CPU to avoid meta tensor issues
    model.to("cpu")
    print("Model moved to CPU.")

    # Preprocessing function
    def preprocess_function(examples):
        # Ensure inputs and targets are strings and handle missing values
        inputs = ["" if ex is None else str(ex) for ex in examples["ee"]]
        targets = ["" if ex is None else str(ex) for ex in examples["fr"]]

        # Tokenize source and target texts
        model_inputs = tokenizer(
            inputs,
            text_target=targets,
            max_length=128,
            truncation=True,
        )
        return model_inputs

    print("Tokenizing dataset...")
    tokenized_datasets = dataset.map(preprocess_function, batched=True, remove_columns=dataset["train"].column_names)

    # Metrics
    metric = evaluate.load("sacrebleu")

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        
        # Replace -100 in labels as we can't decode them
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        
        # Some simple post-processing
        decoded_preds = [pred.strip() for pred in decoded_preds]
        decoded_labels = [[label.strip()] for label in decoded_labels]
        
        result = metric.compute(predictions=decoded_preds, references=decoded_labels)
        return {"bleu": result["score"]}


    class MetricsLoggingCallback(TrainerCallback):
        def __init__(self, model_type: str = "translation"):
            self.model_type = model_type

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return

            epoch_value = getattr(state, "epoch", None)
            if epoch_value is None:
                epoch_int = 0
            else:
                epoch_int = int(epoch_value)

            metrics = dict(logs)
            metrics["global_step"] = getattr(state, "global_step", None)

            log_training_metrics(
                model_type=self.model_type,
                epoch=epoch_int,
                metrics=metrics,
                save_json=True,
            )

    # Training Arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="epoch",  # Changed from evaluation_strategy for newer transformers
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        weight_decay=0.01,
        save_total_limit=3,
        num_train_epochs=3,
        predict_with_generate=True,
        # Use mixed precision only when a CUDA device is available
        fp16=torch.cuda.is_available(),
        push_to_hub=False,
    )

    # Data Collator
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    # Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"] if "validation" in tokenized_datasets else tokenized_datasets["test"],
        # Use tokenizer argument for compatibility with older transformers
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[MetricsLoggingCallback(model_type="translation")],
    )

    print("Starting training...")
    trainer.train()

    eval_split_name = "validation" if "validation" in tokenized_datasets else "test"
    print(f"Running final evaluation on {eval_split_name}...")
    eval_results = trainer.evaluate()
    log_evaluation_results(
        model_type="translation",
        dataset_name=eval_split_name,
        metrics=eval_results,
        save_json=True,
    )

    print(f"Saving model to {OUTPUT_DIR}...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Done.")

if __name__ == "__main__":
    import sys
    # Open with buffering=1 for line buffering
    with open("train.log", "w", buffering=1) as f:
        sys.stdout = f
        sys.stderr = f
        try:
            train_translation()
        except Exception as e:
            import traceback
            traceback.print_exc()
