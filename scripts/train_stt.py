import os
import sys
from pathlib import Path

# Allow running this file directly: `python scripts/train_stt.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import soundfile to ensure datasets uses it for audio decoding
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
from typing import Any, Dict, List, Optional, Union
import torch
import torchaudio
import torchaudio.functional as ta_F
import evaluate

from modules.logging_utils import log_training_metrics, log_evaluation_results

DATASET_PATH = "data/processed_dataset_stt"
MODEL_NAME = "openai/whisper-tiny"  # Using tiny for lower memory usage (39M vs 244M params)
OUTPUT_DIR = "models/stt_ewe"

# Configuration pour accélérer le traitement
MAX_SAMPLES_PER_SPLIT = None  # None pour tout traiter, ou un nombre (ex: 1000) pour tester rapidement
NUM_WORKERS = 2  # Nombre de processus parallèles (ajuster selon votre CPU)
MAX_DURATION_SECONDS = 15.0  # Durée max d'un extrait audio (réduit pour limiter le temps GPU)
MIN_DURATION_SECONDS = 0.3   # Durée min pour ignorer les clips vides
MAX_FILE_SIZE_MB = 50        # Poids max d'un fichier audio

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    max_duration_seconds: float = MAX_DURATION_SECONDS
    min_duration_seconds: float = MIN_DURATION_SECONDS

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        processed_features: List[Dict[str, Union[List[int], torch.Tensor]]] = []

        for feature in features:
            processed = self._prepare_single_example(feature)
            if processed is not None:
                processed_features.append(processed)

        if not processed_features:
            raise ValueError("Aucun échantillon valide dans le batch. Réduisez max_duration_seconds ou nettoyez les données.")

        input_features = [{"input_features": f["input_features"]} for f in processed_features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in processed_features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch

    def _prepare_single_example(self, feature: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        audio_path = feature.get("audio_path")
        sentence = feature.get("sentence", "").strip()

        if not audio_path or not sentence:
            return None

        if not os.path.exists(audio_path):
            return None

        try:
            audio_array, sampling_rate = sf.read(audio_path, dtype="float32")
        except Exception:
            return None

        if audio_array is None or len(audio_array) == 0:
            return None

        if audio_array.ndim > 1:
            audio_array = audio_array.mean(axis=1)

        duration_seconds = len(audio_array) / float(sampling_rate)
        if duration_seconds < self.min_duration_seconds or duration_seconds > self.max_duration_seconds:
            return None

        waveform = torch.from_numpy(audio_array)
        if sampling_rate != 16000:
            waveform = ta_F.resample(waveform.unsqueeze(0), sampling_rate, 16000).squeeze(0)

        audio_array = waveform.numpy()

        input_features = self.processor.feature_extractor(audio_array, sampling_rate=16000).input_features[0]
        labels = self.processor.tokenizer(sentence).input_ids

        return {"input_features": input_features, "labels": labels}


def validate_audio_sample(
    sample: Dict[str, Any],
    *,
    min_duration: float,
    max_duration: float,
    max_file_size_mb: float,
) -> bool:
    audio_path = sample.get("audio_path")
    sentence = sample.get("sentence", "").strip()

    if not audio_path or not sentence:
        return False

    if not os.path.exists(audio_path):
        return False

    try:
        file_size_mb = os.path.getsize(audio_path) / (1024 * 1024)
    except OSError:
        return False

    if file_size_mb > max_file_size_mb:
        return False

    try:
        info = sf.info(audio_path)
    except Exception:
        return False

    duration = getattr(info, "duration", 0.0) or 0.0
    if duration <= 0 and getattr(info, "samplerate", 0) and getattr(info, "frames", 0):
        duration = info.frames / float(info.samplerate)

    if duration < min_duration or duration > max_duration:
        return False

    return True


def limit_split(split_dataset, max_samples: Optional[int], seed: int = 42):
    if max_samples is None or max_samples <= 0:
        return split_dataset

    if len(split_dataset) <= max_samples:
        return split_dataset

    return split_dataset.shuffle(seed=seed).select(range(max_samples))

def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids

    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    wer = metric.compute(predictions=pred_str, references=label_str)

    return {"wer": wer}


class MetricsLoggingCallback(TrainerCallback):
    def __init__(self, model_type: str = "stt"):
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


if __name__ == "__main__":
    # Check for GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if device == "cpu":
        print("WARNING: Training on CPU will be extremely slow.")

    # Create output directory if it doesn't exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("Loading dataset...")
    dataset = load_from_disk(DATASET_PATH)
    
    filtered_suffix = f"filtered_{int(MAX_DURATION_SECONDS)}s"
    if MAX_SAMPLES_PER_SPLIT is not None:
        filtered_suffix += f"_limited_{MAX_SAMPLES_PER_SPLIT}"

    FILTERED_DATA_PATH = os.path.join(PROJECT_ROOT, "data", f"processed_dataset_stt_{filtered_suffix}")

    if os.path.exists(FILTERED_DATA_PATH):
        print(f"Loading filtered dataset from {FILTERED_DATA_PATH}...")
        dataset = load_from_disk(FILTERED_DATA_PATH)
    else:
        print("Nettoyage rapide du dataset (fichiers manquants, trop longs ou corrompus)...")
        filter_workers = max(1, min(NUM_WORKERS, os.cpu_count() or 1))
        dataset = dataset.filter(
            validate_audio_sample,
            fn_kwargs={
                "min_duration": MIN_DURATION_SECONDS,
                "max_duration": MAX_DURATION_SECONDS,
                "max_file_size_mb": MAX_FILE_SIZE_MB,
            },
            num_proc=filter_workers,
            desc="Filtrage des audios valides",
        )

        if MAX_SAMPLES_PER_SPLIT is not None:
            print(f"Réduction automatique du dataset à {MAX_SAMPLES_PER_SPLIT} échantillons (train)")
            dataset["train"] = limit_split(dataset["train"], MAX_SAMPLES_PER_SPLIT)
            reduced_eval = max(1, MAX_SAMPLES_PER_SPLIT // 10)
            dataset["dev"] = limit_split(dataset["dev"], reduced_eval)
            dataset["test"] = limit_split(dataset["test"], reduced_eval)

        print(f"Sauvegarde du dataset filtré dans {FILTERED_DATA_PATH}...")
        dataset.save_to_disk(FILTERED_DATA_PATH)

    print("Loading model and processor...")
    # Use language=None to let the model learn Ewe without forcing a proxy language
    processor = WhisperProcessor.from_pretrained(MODEL_NAME, language=None, task="transcribe")
    
    # Load model with low CPU memory usage to avoid pagination errors
    model = WhisperForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        low_cpu_mem_usage=True,
        use_safetensors=True
    )
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []

    print(f"\nDataset sizes: train={len(dataset['train'])}, dev={len(dataset['dev'])}, test={len(dataset['test'])}")

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        max_duration_seconds=MAX_DURATION_SECONDS,
        min_duration_seconds=MIN_DURATION_SECONDS,
    )
    metric = evaluate.load("wer")

    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        # Very small batch to reduce kernel time per step (Windows TDR)
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        learning_rate=1e-5,
        warmup_steps=500,
        max_steps=1000,
        # Disable gradient checkpointing to avoid runtime errors in backward
        gradient_checkpointing=False,
        # Use mixed precision only when a CUDA device is available
        fp16=torch.cuda.is_available(),
        remove_unused_columns=False,
        eval_strategy="steps",  # Changed from evaluation_strategy for newer transformers
        per_device_eval_batch_size=4,  # Reduced for consistency
        predict_with_generate=True,
        # Slightly shorter generation to reduce compute
        generation_max_length=128,
        save_steps=1000,
        eval_steps=1000,
        logging_steps=25,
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
        eval_dataset=dataset["dev"],  # Using dev split for validation during training
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        # Use tokenizer argument for compatibility with older transformers
        tokenizer=processor.feature_extractor,
        callbacks=[MetricsLoggingCallback(model_type="stt")],
    )

    print("Starting training...")
    trainer.train()

    print("Running final evaluation...")
    eval_results = trainer.evaluate()
    log_evaluation_results(
        model_type="stt",
        dataset_name="test",
        metrics=eval_results,
        save_json=True,
    )
    
    print("Saving model...")
    model.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)
