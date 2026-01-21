"""
Unit tests for STT module
"""
import unittest
import sys
import os

# Add parent directory to path to import modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from modules.stt import STTModule


class TestSTTModule(unittest.TestCase):
    """Test cases for STT module"""
    
    def setUp(self):
        """Set up test fixtures"""
        # Note: This will use base Whisper model if fine-tuned model doesn't exist
        self.stt = STTModule()
    
    def test_module_initialization(self):
        """Test that STT module initializes correctly"""
        self.assertIsNotNone(self.stt)
        self.assertIn(self.stt.device, ['cpu', 'cuda'])
    
    def test_transcribe_method_exists(self):
        """Test that transcribe method exists"""
        self.assertTrue(hasattr(self.stt, 'transcribe'))
        self.assertTrue(callable(self.stt.transcribe))
    
    # def test_transcribe_audio(self):
    #     """Test audio transcription (requires actual audio file)"""
    #     # This test requires an actual audio file
    #     # Uncomment and provide test audio path when available
    #     # result = self.stt.transcribe('path/to/test/audio.wav')
    #     # self.assertIn('text', result)
    #     # self.assertIn('language', result)
    #     pass


if __name__ == '__main__':
    unittest.main()
