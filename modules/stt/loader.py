"""
Model loading utilities for STT module
"""
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration, pipeline
import os


def load_stt_model(model_path="models/stt_ewe"):
    """
    Load STT model (fine-tuned or base Whisper)
    
    Args:
        model_path: Path to fine-tuned model directory
        
    Returns:
        Dictionary containing model components and configuration
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Check if fine-tuned model exists
    if os.path.exists(model_path):
        print(f"Loading fine-tuned model from {model_path}")
        try:
            processor = WhisperProcessor.from_pretrained(model_path)
            model = WhisperForConditionalGeneration.from_pretrained(model_path).to(device)
            return {
                'processor': processor,
                'model': model,
                'device': device,
                'use_pipeline': False
            }
        except Exception as e:
            print(f"Error loading fine-tuned model: {e}. Falling back to base.")
            pipe = pipeline("automatic-speech-recognition", model="openai/whisper-base", device=device)
            return {
                'pipe': pipe,
                'device': device,
                'use_pipeline': True
            }
    else:
        print("Fine-tuned model not found. Using base Whisper model.")
        pipe = pipeline("automatic-speech-recognition", model="openai/whisper-base", device=device)
        return {
            'pipe': pipe,
            'device': device,
            'use_pipeline': True
        }
