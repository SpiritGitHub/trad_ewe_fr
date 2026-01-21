"""
Database initialization
"""
import sqlite3
import os
from .models import DB_PATH, INTERACTIONS_TABLE_SCHEMA


def init_db():
    """Initialize the database and create tables if they don't exist"""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Create interactions table
    cursor.execute(INTERACTIONS_TABLE_SCHEMA)
    
    conn.commit()
    conn.close()
    
    print(f"Database initialized at {DB_PATH}")
