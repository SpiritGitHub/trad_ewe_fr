"""
Model loading utilities for Translation module
"""
from transformers import pipeline, AutoModelForSeq2SeqLM, AutoTokenizer
import os


def load_translation_model(model_path="models/translation_ewe_fr", device="cpu"):
    """
    Load translation model (fine-tuned or base NLLB)
    
    Args:
        model_path: Path to fine-tuned model directory
        device: Device to load model on ('cpu' or 'cuda')
        
    Returns:
        Dictionary containing model components and configuration
    """
    if os.path.exists(model_path):
        print(f"Loading fine-tuned Translation model from {model_path}...")
        try:
            model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(device)
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            return {
                'model': model,
                'tokenizer': tokenizer,
                'device': device,
                'use_pipeline': False
            }
        except Exception as e:
            print(f"Error loading fine-tuned model: {e}. Falling back to base NLLB.")
            translator = pipeline(
                "translation", 
                model="facebook/nllb-200-distilled-600M", 
                device=0 if device == "cuda" else -1
            )
            return {
                'translator': translator,
                'device': device,
                'use_pipeline': True
            }
    else:
        print("Loading base Translation model (NLLB)...")
        translator = pipeline(
            "translation", 
            model="facebook/nllb-200-distilled-600M", 
            device=0 if device == "cuda" else -1
        )
        return {
            'translator': translator,
            'device': device,
            'use_pipeline': True
        }
