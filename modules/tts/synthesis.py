"""
TTS Synthesis module
Handles text-to-speech generation
"""
from gtts import gTTS
import os
import uuid


class TTSModule:
    """Text-to-Speech module for French audio generation"""
    
    def __init__(self, output_folder="outputs"):
        """
        Initialize TTS module
        
        Args:
            output_folder: Directory for generated audio files
        """
        self.output_folder = output_folder
        os.makedirs(output_folder, exist_ok=True)
    
    def synthesize(self, text, lang='fra'):
        """
        Synthesize speech from text
        
        Args:
            text: Text to convert to speech
            lang: Language code ('fra' for French, 'ewe' for Ewe)
            
        Returns:
            Path to generated audio file, or None if synthesis fails
        """
        try:
            # Map language codes for gTTS
            gtts_lang = self._map_lang_to_gtts(lang)
            
            if gtts_lang is None:
                print(f"Warning: TTS not available for language '{lang}'. Using fallback.")
                return self._fallback_synthesis(text, lang)
            
            # Generate speech
            tts = gTTS(text=text, lang=gtts_lang)
            
            # Save to file
            filename = f"{uuid.uuid4()}.mp3"
            filepath = os.path.join(self.output_folder, filename)
            tts.save(filepath)
            
            print(f"Generated TTS audio: {filepath}")
            return filepath
            
        except Exception as e:
            print(f"Error generating TTS: {e}")
            return None
    
    def _map_lang_to_gtts(self, lang):
        """
        Map internal language codes to gTTS codes
        
        Args:
            lang: Internal language code
            
        Returns:
            gTTS language code or None
        """
        lang_map = {
            'fra': 'fr',
            'french': 'fr',
            'fr': 'fr',
            'ewe': None  # gTTS doesn't support Ewe
        }
        return lang_map.get(lang.lower(), 'fr')
    
    def _fallback_synthesis(self, text, lang):
        """
        Fallback when TTS is not available for a language
        
        Args:
            text: Text that couldn't be synthesized
            lang: Language that's not supported
            
        Returns:
            None (no audio generated)
        """
        print(f"TTS fallback: No synthesis available for '{lang}'. Text: {text}")
        # Could implement alternative approaches here:
        # - Use a different TTS provider
        # - Return a pre-recorded message
        # - Generate silence
        return None
