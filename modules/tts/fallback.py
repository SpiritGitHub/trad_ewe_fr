"""
Fallback handlers for TTS when primary synthesis fails
"""


def get_silence_audio(duration_seconds=1):
    """
    Generate a silent audio file as fallback
    
    Args:
        duration_seconds: Duration of silence
        
    Returns:
        Path to silence audio file or None
    """
    # Could implement actual silence generation if needed
    return None


def get_error_message_audio(lang='fra'):
    """
    Get a pre-recorded error message audio
    
    Args:
        lang: Language for error message
        
    Returns:
        Path to error message audio or None
    """
    # Could implement pre-recorded messages
    return None


def fallback_text_display(text):
    """
    Return text for display when audio can't be generated
    
    Args:
        text: Original text
        
    Returns:
        Formatted text for display
    """
    return f"[Audio unavailable] {text}"
