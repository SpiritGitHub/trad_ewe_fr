"""
Script d'entraînement pour la traduction Ewe-Français
Version simplifiée et robuste
"""

import os
import sys
from pathlib import Path

# Configuration du projet
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

print("=" * 80)
print("ENTRAÎNEMENT DU MODÈLE DE TRADUCTION EWE-FRANÇAIS")
print("=" * 80)

from datasets import load_from_disk
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
)
import evaluate
import numpy as np
import torch

# Configuration
DATASET_PATH = "data/processed_dataset_translation"
MODEL_NAME = "facebook/nllb-200-distilled-600M"
OUTPUT_DIR = "models/translation_ewe_fr"
SRC_LANG = "ewe_Latn"
TGT_LANG = "fra_Latn"

def main():
    # Créer le répertoire de sortie
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("\n1. Chargement du dataset...")
    dataset = load_from_disk(DATASET_PATH)
    print(f"   ✓ Dataset chargé: {len(dataset['train'])} exemples d'entraînement")
    
    print("\n2. Chargement du tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        src_lang=SRC_LANG,
        tgt_lang=TGT_LANG,
    )
    tokenizer.src_lang = SRC_LANG
    tokenizer.tgt_lang = TGT_LANG
    print("   ✓ Tokenizer chargé")
    
    print("\n3. Chargement du modèle...")
    print("   (Cela peut prendre quelques minutes...)")
    try:
        # Force CPU loading first to debug
        print("   Tentative de chargement sur CPU...")
        model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_NAME,
            use_safetensors=False, # Disable safetensors to see if it helps
            low_cpu_mem_usage=False,
            device_map=None
        )
        print("   ✓ Modèle chargé en mémoire")
        
        if torch.cuda.is_available():
            print("   Déplacement vers CUDA...")
            model.to("cuda")
            print("   ✓ Modèle déplacé sur CUDA")
        else:
            print("   ⚠ CUDA non disponible, utilisation du CPU")
            
    except Exception as e:
        print(f"   ✗ Erreur lors du chargement du modèle: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    print("\n4. Tokenisation des données...")
    def preprocess_function(examples):
        inputs = [str(ex) if ex is not None else "" for ex in examples["ee"]]
        targets = [str(ex) if ex is not None else "" for ex in examples["fr"]]
        model_inputs = tokenizer(
            inputs,
            text_target=targets,
            max_length=128,
            truncation=True,
        )
        return model_inputs
    
    tokenized_datasets = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=dataset["train"].column_names
    )
    print("   ✓ Tokenisation terminée")
    
    print("\n5. Configuration des métriques...")
    metric = evaluate.load("sacrebleu")
    
    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        decoded_preds = [pred.strip() for pred in decoded_preds]
        decoded_labels = [[label.strip()] for label in decoded_labels]
        result = metric.compute(predictions=decoded_preds, references=decoded_labels)
        return {"bleu": result["score"]}
    
    print("   ✓ Métriques configurées")
    
    print("\n6. Configuration de l'entraînement...")
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        weight_decay=0.01,
        save_total_limit=3,
        num_train_epochs=3,
        predict_with_generate=True,
        fp16=torch.cuda.is_available(),
        push_to_hub=False,
        logging_steps=100,
    )
    
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    
    eval_split_name = "validation" if "validation" in tokenized_datasets else "test"
    
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets[eval_split_name],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    print("   ✓ Trainer initialisé")
    
    print("\n7. DÉMARRAGE DE L'ENTRAÎNEMENT")
    print("=" * 80)
    trainer.train()
    
    print("\n8. Évaluation finale...")
    eval_results = trainer.evaluate()
    print(f"   BLEU Score: {eval_results.get('eval_bleu', 'N/A'):.2f}")
    
    print("\n9. Sauvegarde du modèle...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"   ✓ Modèle sauvegardé dans: {OUTPUT_DIR}")
    
    print("\n" + "=" * 80)
    print("ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS!")
    print("=" * 80)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n✗ ERREUR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
