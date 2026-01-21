"""
STT (Speech-to-Text) Module
Provides transcription functionality for Ewe audio
"""

from .loader import load_stt_model
from .inference import STTModule

__all__ = ['STTModule', 'load_stt_model']
