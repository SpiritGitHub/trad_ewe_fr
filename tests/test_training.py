"""
Test training script with small dataset
"""
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import soundfile as sf
from datasets import load_from_disk
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    TrainerCallback,
)
from dataclasses import dataclass
from typing import Any, Dict, List, Union
import torch
import evaluate

from modules.logging_utils import log_training_metrics, log_evaluation_results

DATASET_PATH = "data/processed_dataset_stt_test"
MODEL_NAME = "openai/whisper-tiny"  # Using tiny for faster testing
OUTPUT_DIR = "models/stt_ewe_test"

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch

def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids

    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    wer = metric.compute(predictions=pred_str, references=label_str)

    return {"wer": wer}


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("Loading test dataset...")
    dataset = load_from_disk(DATASET_PATH)
    
    from datasets import Audio
    dataset = dataset.cast_column("audio", Audio(decode=False))
    
    print("Loading model and processor...")
    processor = WhisperProcessor.from_pretrained(MODEL_NAME, language=None, task="transcribe")
    
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []

    # Define prepare_dataset function
    processed_count = {"success": 0, "failed": 0, "no_file": 0}
    
    def prepare_dataset(batch):
        try:
            if isinstance(batch["audio"], dict):
                audio_path = batch["audio"]["path"]
            else:
                audio_path = batch["audio"]
            
            if not os.path.exists(audio_path):
                processed_count["no_file"] += 1
                return {"input_features": None, "labels": None}
            
            audio_array, sampling_rate = sf.read(audio_path)
            
            if len(audio_array) == 0:
                processed_count["failed"] += 1
                return {"input_features": None, "labels": None}
            
            input_features = processor.feature_extractor(audio_array, sampling_rate=sampling_rate).input_features[0]
            labels = processor.tokenizer(batch["sentence"]).input_ids
            
            processed_count["success"] += 1
            return {"input_features": input_features, "labels": labels}
            
        except Exception as e:
            if processed_count["failed"] < 3:
                print(f"Error: {e}")
            processed_count["failed"] += 1
            return {"input_features": None, "labels": None}

    print("Preprocessing dataset...")
    dataset = dataset.map(
        prepare_dataset, 
        remove_columns=dataset["train"].column_names,
        desc="Processing audio files"
    )
    
    print(f"\nProcessing statistics:")
    print(f"  Success: {processed_count['success']}")
    print(f"  Failed: {processed_count['failed']}")
    print(f"  No file: {processed_count['no_file']}")
    
    print("\nFiltering out corrupted files...")
    dataset = dataset.filter(
        lambda x: x["input_features"] is not None,
        desc="Filtering valid samples"
    )
    
    print(f"\nDataset sizes after filtering: train={len(dataset['train'])}, dev={len(dataset['dev'])}, test={len(dataset['test'])}")
    
    if len(dataset['train']) == 0:
        print("\nERROR: No valid samples! Cannot train.")
        sys.exit(1)

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
    metric = evaluate.load("wer")

    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=1e-5,
        warmup_steps=50,
        max_steps=100,  # Just 100 steps for testing
        gradient_checkpointing=True,
        fp16=False,  # Disabled for CPU testing
        eval_strategy="steps",
        per_device_eval_batch_size=2,
        predict_with_generate=True,
        generation_max_length=225,
        save_steps=50,
        eval_steps=50,
        logging_steps=10,
        report_to=["tensorboard"],
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        push_to_hub=False,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["dev"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
    )

    print("\nStarting test training (100 steps)...")
    trainer.train()

    print("\nTest training completed successfully!")
    print("Full dataset can now be trained with scripts/train_stt.py")
