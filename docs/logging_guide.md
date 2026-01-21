# Logging System

## Overview

The project includes a comprehensive logging system that tracks:

- **Training metrics** (loss, accuracy, epoch)
- **Evaluation results** (WER, BLEU, chrF) in JSON format
- **Translation operations** (timings, text, languages)

All logs are saved in the `logs/` directory with organized subdirectories.

---

## Directory Structure

```
logs/
├── training/           # Training logs and metrics
│   ├── stt_training.log
│   ├── stt_metrics_20260121_082000.json
│   └── translation_training.log
│
├── evaluation/         # Evaluation results
│   ├── stt_evaluation.log
│   ├── stt_eval_test_set_20260121_083000.json
│   └── translation_eval_test_set_20260121_083000.json
│
└── operations/         # Runtime operation logs
    ├── translations_20260121.log
    └── translations_20260121.json
```

---

## Using the Logging System

### 1. Training Logs

Logs are automatically saved when using the provided example:

```python
from modules.logging_utils import log_training_metrics

# During training
log_training_metrics(
    model_type='stt',  # or 'translation'
    epoch=5,
    metrics={
        'loss': 0.234,
        'eval_loss': 0.289,
        'learning_rate': 1e-5
    },
    save_json=True
)
```

**Output**: Creates both `.log` and `.json` files in `logs/training/`

---

### 2. Evaluation Logs

After evaluating your model:

```python
from modules.evaluation import calculate_wer, calculate_bleu
from modules.logging_utils import log_evaluation_results

# Evaluate
wer_score = calculate_wer(references, hypotheses)
bleu_score = calculate_bleu(references, hypotheses)

# Log results
log_evaluation_results(
    model_type='stt',
    dataset_name='test_set',
    metrics={
        'wer': wer_score,
        'bleu': bleu_score,
        'num_samples': 100
    },
    save_json=True
)
```

**Output**: `logs/evaluation/stt_eval_test_set_TIMESTAMP.json`

**JSON Format**:

```json
{
  "model_type": "stt",
  "dataset": "test_set",
  "timestamp": "2026-01-21T08:30:00",
  "metrics": {
    "wer": 0.15,
    "bleu": 45.2,
    "num_samples": 100
  }
}
```

---

### 3. Operation Logs (Automatic)

Translation operations are logged automatically in `app.py`:

**JSON Format** (`logs/operations/translations_YYYYMMDD.json`):

```json
{
  "date": "20260121",
  "operations": [
    {
      "timestamp": "2026-01-21T08:45:23",
      "source_lang": "ewe",
      "target_lang": "fra",
      "source_text": "Woezɔ nyuie",
      "translated_text": "Bonne journée",
      "timings": {
        "stt_seconds": 1.23,
        "translation_seconds": 0.45,
        "tts_seconds": 0.89,
        "total_seconds": 2.57
      }
    }
  ]
}
```

---

## Analyzing Logs

### View Training Progress

```python
from modules.logging_utils import analyze_training_progress

analysis = analyze_training_progress('stt')
print(analysis)
```

**Output**:

```python
{
    'model_type': 'stt',
    'total_epochs': 10,
    'start_time': '20260121_080000',
    'best_epoch': {'epoch': 7, 'loss': 0.123, ...},
    'final_metrics': {'epoch': 10, 'loss': 0.145, ...}
}
```

### Get All Metric Files

```python
from modules.logging_utils import get_metrics_summary

# Get all training metrics for STT
metrics_files = get_metrics_summary('stt', 'training')
for file in metrics_files:
    print(file)
```

---

## Optimization Workflow

1. **Train your model** (logs automatically saved)
2. **Check training logs**: `logs/training/stt_metrics_*.json`
3. **Evaluate model**: Use evaluation module
4. **Check evaluation logs**: `logs/evaluation/stt_eval_*.json`
5. **Analyze performance**: Review JSON metrics
6. **Optimize**: Adjust hyperparameters based on metrics
7. **Repeat**: Train again with improved settings

---

## Integration Guide

See `scripts/example_training_with_logging.py` for complete integration examples.

**Key Points**:

- All logs are timestamped
- JSON format allows easy parsing and analysis
- Operation logs track real-time performance
- Automatic logging requires minimal code changes

---

## Best Practices

✅ **Review logs regularly** to track model improvements  
✅ **Compare JSON metrics** across training runs  
✅ **Monitor operation timings** for performance bottlenecks  
✅ **Archive old logs** periodically to save space  
✅ **Use evaluation metrics** to decide when to stop training
