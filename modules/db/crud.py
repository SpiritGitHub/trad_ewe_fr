"""
CRUD operations for database interactions
"""
import sqlite3
from datetime import datetime
from .models import DB_PATH


def log_interaction(source_lang, target_lang, transcription, translation, audio_path, session_id):
    """
    Log a translation interaction to the database
    
    Args:
        source_lang: Source language code
        target_lang: Target language code
        transcription: Original transcribed text
        translation: Translated text
        audio_path: Path to source audio file
        session_id: Session identifier
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    cursor.execute(
        """INSERT INTO interactions 
           (timestamp, source_language, target_language, transcription, translation, audio_path, session_id) 
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (timestamp, source_lang, target_lang, transcription, translation, audio_path, session_id)
    )
    
    conn.commit()
    conn.close()


def get_history(limit=100):
    """
    Retrieve interaction history from the database
    
    Args:
        limit: Maximum number of records to retrieve
        
    Returns:
        List of interaction records (tuples)
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute(
        "SELECT * FROM interactions ORDER BY timestamp DESC LIMIT ?",
        (limit,)
    )
    
    rows = cursor.fetchall()
    conn.close()
    
    return rows
