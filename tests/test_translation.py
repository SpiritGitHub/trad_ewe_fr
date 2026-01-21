"""
Unit tests for Translation module
"""
import unittest
import sys
import os

# Add parent directory to path to import modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from modules.translation import TranslationModule
from modules.translation.lang_map import map_language_code, LANGUAGE_CODES


class TestTranslationModule(unittest.TestCase):
    """Test cases for Translation module"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.translator = TranslationModule()
    
    def test_module_initialization(self):
        """Test that Translation module initializes correctly"""
        self.assertIsNotNone(self.translator)
    
    def test_translate_method_exists(self):
        """Test that translate method exists"""
        self.assertTrue(hasattr(self.translator, 'translate'))
        self.assertTrue(callable(self.translator.translate))
    
    def test_language_mapping(self):
        """Test language code mapping"""
        self.assertEqual(map_language_code('ewe'), 'ewe_Latn')
        self.assertEqual(map_language_code('fra'), 'fra_Latn')
        self.assertEqual(map_language_code('fr'), 'fra_Latn')
    
    # def test_translate_text(self):
    #     """Test actual translation (requires model)"""
    #     # Uncomment when ready to test with actual model
    #     # result = self.translator.translate("Bonjour", "fra", "ewe")
    #     # self.assertIsInstance(result, str)
    #     # self.assertGreater(len(result), 0)
    #     pass


if __name__ == '__main__':
    unittest.main()
