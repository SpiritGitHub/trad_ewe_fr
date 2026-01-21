"""
Unit tests for TTS module
"""
import unittest
import sys
import os

# Add parent directory to path to import modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from modules.tts import TTSModule


class TestTTSModule(unittest.TestCase):
    """Test cases for TTS module"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.tts = TTSModule()
    
    def test_module_initialization(self):
        """Test that TTS module initializes correctly"""
        self.assertIsNotNone(self.tts)
        self.assertTrue(os.path.exists(self.tts.output_folder))
    
    def test_synthesize_method_exists(self):
        """Test that synthesize method exists"""
        self.assertTrue(hasattr(self.tts, 'synthesize'))
        self.assertTrue(callable(self.tts.synthesize))
    
    def test_language_mapping(self):
        """Test language code mapping to gTTS"""
        self.assertEqual(self.tts._map_lang_to_gtts('fra'), 'fr')
        self.assertEqual(self.tts._map_lang_to_gtts('french'), 'fr')
        self.assertIsNone(self.tts._map_lang_to_gtts('ewe'))
    
    # def test_synthesize_french(self):
    #     """Test French TTS synthesis"""
    #     # Uncomment to test actual synthesis
    #     # result = self.tts.synthesize("Bonjour le monde", "fra")
    #     # self.assertIsNotNone(result)
    #     # self.assertTrue(os.path.exists(result))
    #     pass


if __name__ == '__main__':
    unittest.main()
