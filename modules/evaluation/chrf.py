"""
chrF Score calculation
Character-level F-score for translation evaluation
"""
import sacrebleu


def calculate_chrf(references, hypothesis):
    """
    Calculate chrF score for translation quality
    
    Args:
        references: Ground truth translation(s) - list of strings
        hypothesis: Model-generated translation - single string
        
    Returns:
        chrF score (float)
    """
    # sacrebleu expects references as a list of lists
    if isinstance(references, str):
        references = [references]
    
    chrf = sacrebleu.corpus_chrf([hypothesis], [[ref] for ref in references])
    return chrf.score


def calculate_chrf_batch(references_batch, hypotheses_batch):
    """
    Calculate chrF for a batch of translations
    
    Args:
        references_batch: List of reference translations
        hypotheses_batch: List of hypothesis translations
        
    Returns:
        chrF score (float)
    """
    chrf = sacrebleu.corpus_chrf(hypotheses_batch, [references_batch])
    return chrf.score
