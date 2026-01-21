"""
Unit tests for Database module
"""
import unittest
import sys
import os
import tempfile

# Add parent directory to path to import modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from modules.db import init_db, log_interaction, get_history
from modules.db.models import DB_PATH


class TestDatabaseModule(unittest.TestCase):
    """Test cases for Database module"""
    
    def setUp(self):
        """Set up test fixtures"""
        # Use a temporary database for testing
        init_db()
    
    def test_init_db(self):
        """Test database initialization"""
        self.assertTrue(os.path.exists(DB_PATH))
    
    def test_log_interaction(self):
        """Test logging an interaction"""
        log_interaction(
            source_lang='ewe',
            target_lang='fra',
            transcription='Test transcription',
            translation='Test translation',
            audio_path='test/path.wav',
            session_id='test-session-123'
        )
        
        # Verify it was logged
        history = get_history(limit=1)
        self.assertEqual(len(history), 1)
        self.assertIn('Test transcription', history[0])
    
    def test_get_history(self):
        """Test retrieving history"""
        history = get_history()
        self.assertIsInstance(history, list)


if __name__ == '__main__':
    unittest.main()
