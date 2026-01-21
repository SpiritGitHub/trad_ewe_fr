"""
BLEU Score calculation
Used for evaluating translation quality
"""
import sacrebleu


def calculate_bleu(references, hypothesis):
    """
    Calculate BLEU score for translation quality
    
    Args:
        references: Ground truth translation(s) - list of strings
        hypothesis: Model-generated translation - single string
        
    Returns:
        BLEU score object with score attribute
    """
    # sacrebleu expects references as a list of lists
    if isinstance(references, str):
        references = [references]
    
    bleu = sacrebleu.corpus_bleu([hypothesis], [[ref] for ref in references])
    return bleu.score


def calculate_bleu_batch(references_batch, hypotheses_batch):
    """
    Calculate BLEU for a batch of translations
    
    Args:
        references_batch: List of reference translations
        hypotheses_batch: List of hypothesis translations
        
    Returns:
        BLEU score (float)
    """
    bleu = sacrebleu.corpus_bleu(hypotheses_batch, [references_batch])
    return bleu.score
