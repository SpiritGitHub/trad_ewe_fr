"""
Word Error Rate (WER) calculation
Used for evaluating STT model performance
"""
import jiwer


def calculate_wer(reference, hypothesis):
    """
    Calculate Word Error Rate between reference and hypothesis
    
    Args:
        reference: Ground truth transcription (string or list of strings)
        hypothesis: Model-generated transcription (string or list of strings)
        
    Returns:
        WER score (float, 0.0 = perfect, 1.0 = completely wrong)
    """
    wer = jiwer.wer(reference, hypothesis)
    return wer


def calculate_wer_batch(references, hypotheses):
    """
    Calculate WER for a batch of transcriptions
    
    Args:
        references: List of ground truth transcriptions
        hypotheses: List of model-generated transcriptions
        
    Returns:
        Average WER score
    """
    if len(references) != len(hypotheses):
        raise ValueError("References and hypotheses must have the same length")
    
    total_wer = sum(calculate_wer(ref, hyp) for ref, hyp in zip(references, hypotheses))
    return total_wer / len(references)
