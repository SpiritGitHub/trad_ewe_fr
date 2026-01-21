"""
Translation Module
Provides bidirectional Ewe-French translation
"""

from .loader import load_translation_model
from .inference import TranslationModule
from .lang_map import LANGUAGE_CODES, map_language_code

__all__ = ['TranslationModule', 'load_translation_model', 'LANGUAGE_CODES', 'map_language_code']
