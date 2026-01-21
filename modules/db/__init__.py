"""
Database Module
Handles interaction logging and history retrieval
"""

from .init_db import init_db
from .crud import log_interaction, get_history

__all__ = ['init_db', 'log_interaction', 'get_history']
