"""
Logging utilities for the translation system
Handles training logs, evaluation metrics, and operation logs
"""
import json
import logging
import os
from datetime import datetime
from pathlib import Path


# Create logs directory
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)

# Sub-directories for different log types
TRAINING_LOGS_DIR = LOGS_DIR / "training"
EVALUATION_LOGS_DIR = LOGS_DIR / "evaluation"
OPERATION_LOGS_DIR = LOGS_DIR / "operations"

for log_dir in [TRAINING_LOGS_DIR, EVALUATION_LOGS_DIR, OPERATION_LOGS_DIR]:
    log_dir.mkdir(exist_ok=True)


_TRAINING_RUN_FILES = {}


def get_logger(name, log_file=None, level=logging.INFO):
    """
    Create a logger with console and file handlers
    
    Args:
        name: Logger name
        log_file: Optional log file path
        level: Logging level
        
    Returns:
        Logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Avoid adding duplicate handlers
    if logger.handlers:
        return logger
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler if log_file specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_format = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
    
    return logger


def log_training_metrics(model_type, epoch, metrics, save_json=True):
    """
    Log training metrics for a model
    
    Args:
        model_type: 'stt' or 'translation'
        epoch: Current epoch number
        metrics: Dict of metrics (loss, accuracy, etc.)
        save_json: Whether to save metrics as JSON
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = TRAINING_LOGS_DIR / f"{model_type}_training.log"
    
    logger = get_logger(f"training.{model_type}", log_file)
    
    # Log to text file
    logger.info(f"Epoch {epoch}: {metrics}")
    
    # Save as JSON for analysis
    if save_json:
        # Keep a stable JSON file per training run so repeated on_log calls append
        # instead of creating one file per callback.
        json_file = _TRAINING_RUN_FILES.get(model_type)
        if json_file is None:
            json_file = TRAINING_LOGS_DIR / f"{model_type}_metrics_{timestamp}.json"
            _TRAINING_RUN_FILES[model_type] = json_file
        
        # Load existing metrics if file exists
        if json_file.exists():
            with open(json_file, 'r', encoding='utf-8') as f:
                all_metrics = json.load(f)
        else:
            all_metrics = {
                "model_type": model_type,
                "start_time": timestamp,
                "epochs": []
            }
        
        # Add current epoch metrics
        all_metrics["epochs"].append(
            {
                "epoch": epoch,
                "timestamp": datetime.now().isoformat(),
                **metrics,
            }
        )
        
        # Save updated metrics
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(all_metrics, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Metrics saved to {json_file}")


def log_evaluation_results(model_type, dataset_name, metrics, save_json=True):
    """
    Log evaluation results with metrics
    
    Args:
        model_type: 'stt' or 'translation'
        dataset_name: Name of evaluation dataset
        metrics: Dict of evaluation metrics (WER, BLEU, chrF, etc.)
        save_json: Whether to save as JSON
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = EVALUATION_LOGS_DIR / f"{model_type}_evaluation.log"
    
    logger = get_logger(f"evaluation.{model_type}", log_file)
    
    # Log to text file
    logger.info(f"Evaluation on {dataset_name}: {metrics}")
    
    # Save as JSON
    if save_json:
        json_file = EVALUATION_LOGS_DIR / f"{model_type}_eval_{dataset_name}_{timestamp}.json"
        
        evaluation_data = {
            "model_type": model_type,
            "dataset": dataset_name,
            "timestamp": datetime.now().isoformat(),
            "metrics": metrics
        }
        
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(evaluation_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Evaluation results saved to {json_file}")
        
        return json_file
    
    return None


def log_translation_operation(
    source_lang, 
    target_lang, 
    source_text, 
    translated_text,
    stt_time=None,
    translation_time=None,
    tts_time=None,
    total_time=None
):
    """
    Log a translation operation with timing information
    
    Args:
        source_lang: Source language code
        target_lang: Target language code
        source_text: Original text
        translated_text: Translated text
        stt_time: STT processing time (seconds)
        translation_time: Translation processing time (seconds)
        tts_time: TTS processing time (seconds)
        total_time: Total processing time (seconds)
    """
    timestamp = datetime.now().strftime("%Y%m%d")
    log_file = OPERATION_LOGS_DIR / f"translations_{timestamp}.log"
    json_file = OPERATION_LOGS_DIR / f"translations_{timestamp}.json"
    
    logger = get_logger("operations.translation", log_file)
    
    # Log to text file
    logger.info(
        f"{source_lang}->{target_lang}: '{source_text[:50]}...' -> '{translated_text[:50]}...' "
        f"(Total: {total_time:.2f}s)"
    )
    
    # Save detailed JSON log
    operation_data = {
        "timestamp": datetime.now().isoformat(),
        "source_lang": source_lang,
        "target_lang": target_lang,
        "source_text": source_text,
        "translated_text": translated_text,
        "timings": {
            "stt_seconds": stt_time,
            "translation_seconds": translation_time,
            "tts_seconds": tts_time,
            "total_seconds": total_time
        }
    }
    
    # Append to JSON file
    if json_file.exists():
        with open(json_file, 'r', encoding='utf-8') as f:
            operations = json.load(f)
    else:
        operations = {
            "date": timestamp,
            "operations": []
        }
    
    operations["operations"].append(operation_data)
    
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(operations, f, indent=2, ensure_ascii=False)


def get_metrics_summary(model_type, metric_type="training"):
    """
    Get summary of all metrics for a model
    
    Args:
        model_type: 'stt' or 'translation'
        metric_type: 'training' or 'evaluation'
        
    Returns:
        List of metric files
    """
    if metric_type == "training":
        log_dir = TRAINING_LOGS_DIR
        pattern = f"{model_type}_metrics_*.json"
    else:
        log_dir = EVALUATION_LOGS_DIR
        pattern = f"{model_type}_eval_*.json"
    
    metric_files = list(log_dir.glob(pattern))
    return sorted(metric_files, reverse=True)  # Most recent first


def analyze_training_progress(model_type):
    """
    Analyze training progress from saved metrics
    
    Args:
        model_type: 'stt' or 'translation'
        
    Returns:
        Dict with analysis summary
    """
    metric_files = get_metrics_summary(model_type, "training")
    
    if not metric_files:
        return {"error": "No training metrics found"}
    
    # Load most recent metrics file
    with open(metric_files[0], 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    epochs = data.get("epochs", [])
    
    if not epochs:
        return {"error": "No epoch data found"}
    
    analysis = {
        "model_type": model_type,
        "total_epochs": len(epochs),
        "start_time": data.get("start_time"),
        "best_epoch": None,
        "final_metrics": epochs[-1] if epochs else None
    }
    
    # Find best epoch (lowest loss if available)
    if epochs and "loss" in epochs[0]:
        best = min(epochs, key=lambda x: x.get("loss", float('inf')))
        analysis["best_epoch"] = best
    
    return analysis
