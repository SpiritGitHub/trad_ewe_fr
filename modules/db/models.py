"""
Database schema models
"""

# Database configuration
DB_PATH = "database/translations.db"

# SQL Schema
INTERACTIONS_TABLE_SCHEMA = '''
    CREATE TABLE IF NOT EXISTS interactions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        source_language TEXT,
        target_language TEXT,
        transcription TEXT,
        translation TEXT,
        audio_path TEXT,
        session_id TEXT
    )
'''
