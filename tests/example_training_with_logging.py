"""
Example script showing how to use logging in training
Update your train_stt.py and train_translation.py to include this logging
"""
import sys
from pathlib import Path

# Allow running this file directly: `python scripts/example_training_with_logging.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.logging_utils import log_training_metrics, log_evaluation_results, analyze_training_progress
from modules.evaluation import calculate_wer
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments
import time

# Example training callback to log metrics
class MetricsLoggingCallback:
    """Callback to log metrics during training"""
    
    def __init__(self, model_type='stt'):
        self.model_type = model_type
    
    def on_log(self, args, state, control, logs=None, **kwargs):
        """Called when logging occurs during training"""
        if logs:
            epoch = state.epoch if hasattr(state, 'epoch') else 0
            
            # Log metrics
            log_training_metrics(
                model_type=self.model_type,
                epoch=int(epoch),
                metrics=logs,
                save_json=True
            )


# Example: Adding to your training script
def train_model_with_logging(model_type='stt'):
    """
    Example function showing how to integrate logging
    Add this to your train_stt.py or train_translation.py
    """
    
    # Your existing training setup...
    training_args = Seq2SeqTrainingArguments(
        output_dir=f"models/{model_type}",
        # ... other args
    )
    
    # Create trainer with logging callback
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        # Add callback for logging
        callbacks=[MetricsLoggingCallback(model_type=model_type)]
    )
    
    # Train
    trainer.train()
    
    # After training, evaluate and log results
    eval_results = trainer.evaluate()
    
    log_evaluation_results(
        model_type=model_type,
        dataset_name="validation_set",
        metrics=eval_results,
        save_json=True
    )
    
    # Analyze training progress
    analysis = analyze_training_progress(model_type)
    print(f"Training Analysis: {analysis}")


# Example: Manual logging during custom training loop
def custom_training_with_logging():
    """
    If you have a custom training loop, log like this
    """
    model_type = 'stt'
    
    for epoch in range(num_epochs):
        # Your training code...
        train_loss = 0.5  # example
        
        # Log after each epoch
        log_training_metrics(
            model_type=model_type,
            epoch=epoch,
            metrics={
                'loss': train_loss,
                'learning_rate': 1e-5,
                # Add any other metrics you want to track
            },
            save_json=True
        )
    
    # Final evaluation
    wer_score = calculate_wer(references, predictions)
    
    log_evaluation_results(
        model_type=model_type,
        dataset_name='test_set',
        metrics={
            'wer': wer_score,
            'samples_evaluated': len(references)
        },
        save_json=True
    )


if __name__ == "__main__":
    print("This is an example file showing how to add logging to your training scripts.")
    print("Copy the relevant parts to train_stt.py and train_translation.py")
