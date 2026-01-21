"""
STT Inference module
Handles audio transcription
"""
import librosa
from .loader import load_stt_model
from .utils import load_audio


class STTModule:
    """Speech-to-Text module for Ewe audio transcription"""
    
    def __init__(self, model_path="models/stt_ewe"):
        """
        Initialize STT module
        
        Args:
            model_path: Path to fine-tuned model (falls back to base Whisper if not found)
        """
        model_config = load_stt_model(model_path)
        
        self.device = model_config['device']
        self.use_pipeline = model_config['use_pipeline']
        
        if self.use_pipeline:
            self.pipe = model_config['pipe']
        else:
            self.processor = model_config['processor']
            self.model = model_config['model']
    
    def transcribe(self, audio_path, previous_text=None):
        """
        Transcribe audio file
        
        Args:
            audio_path: Path to audio file
            previous_text: Optional previous transcription for context
            
        Returns:
            Dictionary with 'language' and 'text' keys
        """
        # Load and preprocess audio
        audio, rate = load_audio(audio_path, sampling_rate=16000)
        
        if self.use_pipeline:
            # Using pipeline (base model)
            result = self.pipe(audio_path, return_timestamps=False)
            text = result["text"]
            return {"language": "auto", "text": text}
        else:
            # Using fine-tuned model
            input_features = self.processor(
                audio, 
                sampling_rate=16000, 
                return_tensors="pt"
            ).input_features.to(self.device)
            
            # Generate transcription
            predicted_ids = self.model.generate(input_features)
            transcription = self.processor.batch_decode(
                predicted_ids, 
                skip_special_tokens=True
            )[0]
            
            # Return with detected language (Ewe for fine-tuned model)
            return {"language": "ewe", "text": transcription}
