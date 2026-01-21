"""
Translation inference module
Handles bidirectional Ewe-French translation with context awareness
"""
from .loader import load_translation_model
from .lang_map import map_language_code


class TranslationModule:
    """Bidirectional Ewe-French translation module with context support"""
    
    def __init__(self, model_path="models/translation_ewe_fr"):
        """
        Initialize Translation module
        
        Args:
            model_path: Path to fine-tuned model (falls back to base NLLB if not found)
        """
        self.device = "cpu"  # or "cuda" if available
        model_config = load_translation_model(model_path, self.device)
        
        self.use_pipeline = model_config['use_pipeline']
        
        if self.use_pipeline:
            self.translator = model_config['translator']
        else:
            self.model = model_config['model']
            self.tokenizer = model_config['tokenizer']
    
    def translate(self, text, src_lang, tgt_lang, context_text=None):
        """
        Translate text with optional context awareness
        
        Args:
            text: Text to translate
            src_lang: Source language code ('ewe' or 'fra')
            tgt_lang: Target language code ('ewe' or 'fra')
            context_text: Optional previous text for context
            
        Returns:
            Translated text string
        """
        print(f"Translating '{text}' from {src_lang} to {tgt_lang}...")
        
        # Map to NLLB codes
        src_code = map_language_code(src_lang)
        tgt_code = map_language_code(tgt_lang)
        
        # Helper function to run translation
        def run_translation(t):
            if self.use_pipeline:
                return self.translator(t, src_lang=src_code, tgt_lang=tgt_code)[0]['translation_text']
            else:
                self.tokenizer.src_lang = src_code
                inputs = self.tokenizer(t, return_tensors="pt").to(self.device)
                forced_bos_token_id = self.tokenizer.lang_code_to_id[tgt_code]
                generated_tokens = self.model.generate(
                    **inputs, 
                    forced_bos_token_id=forced_bos_token_id, 
                    max_length=128
                )
                return self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
        
        # Context-aware translation logic
        if context_text and len(context_text.strip()) > 0:
            # Translate with context for better coherence
            full_input = f"{context_text} {text}"
            
            ctx_trans = run_translation(context_text)
            full_trans = run_translation(full_input)
            
            # Try to strip context translation from full translation
            if full_trans.startswith(ctx_trans):
                translated_text = full_trans[len(ctx_trans):].strip()
            else:
                # Fallback: translate independently if context doesn't match
                translated_text = run_translation(text)
        else:
            # No context - simple translation
            translated_text = run_translation(text)
        
        return translated_text
