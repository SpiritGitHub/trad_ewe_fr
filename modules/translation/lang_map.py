"""
Language code mapping for NLLB model
"""

# NLLB-200 language codes
LANGUAGE_CODES = {
    'ewe': 'ewe_Latn',
    'fra': 'fra_Latn',
    'french': 'fra_Latn',
    'fr': 'fra_Latn'
}


def map_language_code(lang_code):
    """
    Map simple language code to NLLB format
    
    Args:
        lang_code: Simple language code ('ewe', 'fra', 'fr', etc.)
        
    Returns:
        NLLB language code (e.g., 'ewe_Latn', 'fra_Latn')
    """
    lang_code_lower = lang_code.lower()
    
    if lang_code_lower in LANGUAGE_CODES:
        return LANGUAGE_CODES[lang_code_lower]
    
    # Default fallback
    if 'ewe' in lang_code_lower:
        return 'ewe_Latn'
    elif 'fr' in lang_code_lower:
        return 'fra_Latn'
    
    # Return as-is if no mapping found
    return lang_code
