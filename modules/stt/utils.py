"""
Audio preprocessing utilities for STT
"""
import librosa


def load_audio(audio_path, sampling_rate=16000):
    """
    Load and resample audio file
    
    Args:
        audio_path: Path to audio file
        sampling_rate: Target sampling rate (default: 16000 for Whisper)
        
    Returns:
        Tuple of (audio_array, sampling_rate)
    """
    audio, rate = librosa.load(audio_path, sr=sampling_rate)
    return audio, rate


def preprocess_audio(audio, target_length=None):
    """
    Preprocess audio (padding, normalization, etc.)
    
    Args:
        audio: Audio array
        target_length: Optional target length for padding/trimming
        
    Returns:
        Preprocessed audio array
    """
    # Add preprocessing logic as needed
    return audio
