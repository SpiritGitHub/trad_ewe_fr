"""
Script d'entraînement complet pour la traduction Ewe-Français
Fichier autonome et fonctionnel
"""

import sys
import os
from pathlib import Path
import json
import logging
import shutil
from datetime import datetime
from tqdm.auto import tqdm

# Éviter que Transformers charge les parties vision (torchvision),
# ce qui casse si torchvision est mal installé
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")

# Configuration du projet
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Imports des bibliothèques nécessaires
from datasets import load_from_disk
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
    TrainerCallback,
)
import evaluate
import numpy as np
import torch

# ========== CONFIGURATION ==========
DATASET_PATH = "data/processed_dataset_translation"
MODEL_NAME = "facebook/nllb-200-distilled-600M"
OUTPUT_DIR = "models/translation_ewe_fr"

# Répertoire où stocker une copie locale du modèle de base NLLB
BASE_MODEL_DIR = Path("models") / "nllb_200_distilled_600M_base"

SRC_LANG = "ewe_Latn"  # Code NLLB pour l'Ewe
TGT_LANG = "fra_Latn"  # Code NLLB pour le Français

# Paramètres d'entraînement
NUM_TRAIN_EPOCHS = 3
LEARNING_RATE = 2e-5
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 16
MAX_LENGTH = 128
WEIGHT_DECAY = 0.01
SAVE_TOTAL_LIMIT = 3

# Répertoires de logs
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)
TRAINING_LOGS_DIR = LOGS_DIR / "training"
EVALUATION_LOGS_DIR = LOGS_DIR / "evaluation"
TRAINING_LOGS_DIR.mkdir(exist_ok=True)
EVALUATION_LOGS_DIR.mkdir(exist_ok=True)

# ========== FONCTIONS UTILITAIRES ==========

def print_section(title):
    """Affiche un titre de section formaté"""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80 + "\n")


def save_training_metrics(epoch, metrics, model_type="translation"):
    """Sauvegarde les métriques d'entraînement en JSON"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_file = TRAINING_LOGS_DIR / f"{model_type}_metrics_{timestamp}.json"
    
    # Charger les métriques existantes si le fichier existe
    if json_file.exists():
        with open(json_file, 'r', encoding='utf-8') as f:
            all_metrics = json.load(f)
    else:
        all_metrics = {
            "model_type": model_type,
            "start_time": timestamp,
            "epochs": []
        }
    
    # Ajouter les métriques de l'époque actuelle
    all_metrics["epochs"].append({
        "epoch": epoch,
        "timestamp": datetime.now().isoformat(),
        **metrics
    })
    
    # Sauvegarder
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Métriques sauvegardées dans: {json_file}")


def save_evaluation_results(dataset_name, metrics, model_type="translation"):
    """Sauvegarde les résultats d'évaluation en JSON"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_file = EVALUATION_LOGS_DIR / f"{model_type}_eval_{dataset_name}_{timestamp}.json"
    
    evaluation_data = {
        "model_type": model_type,
        "dataset": dataset_name,
        "timestamp": datetime.now().isoformat(),
        "metrics": metrics
    }
    
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(evaluation_data, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Résultats d'évaluation sauvegardés dans: {json_file}")
    return json_file


class MetricsLoggingCallback(TrainerCallback):
    """Callback pour enregistrer les métriques pendant l'entraînement"""
    
    def __init__(self, model_type="translation"):
        self.model_type = model_type
        self.metrics_file = None
        self.all_metrics = None
    
    def on_train_begin(self, args, state, control, **kwargs):
        """Initialiser le fichier de métriques au début de l'entraînement"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.metrics_file = TRAINING_LOGS_DIR / f"{self.model_type}_metrics_{timestamp}.json"
        self.all_metrics = {
            "model_type": self.model_type,
            "start_time": timestamp,
            "config": {
                "learning_rate": LEARNING_RATE,
                "batch_size": TRAIN_BATCH_SIZE,
                "epochs": NUM_TRAIN_EPOCHS,
                "max_length": MAX_LENGTH
            },
            "epochs": []
        }
    
    def on_log(self, args, state, control, logs=None, **kwargs):
        """Enregistrer les métriques à chaque log"""
        if not logs:
            return
        
        epoch_value = getattr(state, "epoch", None)
        epoch_int = int(epoch_value) if epoch_value is not None else 0
        
        metrics = dict(logs)
        metrics["global_step"] = getattr(state, "global_step", None)
        
        # Afficher les métriques dans la console
        if "loss" in metrics:
            print(f"Époque {epoch_int} - Étape {metrics.get('global_step', 'N/A')} - Loss: {metrics['loss']:.4f}")
        
        # Ajouter à la liste
        self.all_metrics["epochs"].append({
            "epoch": epoch_int,
            "timestamp": datetime.now().isoformat(),
            **metrics
        })
        
        # Sauvegarder après chaque log
        if self.metrics_file:
            with open(self.metrics_file, 'w', encoding='utf-8') as f:
                json.dump(self.all_metrics, f, indent=2, ensure_ascii=False)
    
    def on_train_end(self, args, state, control, **kwargs):
        """Afficher un résumé à la fin de l'entraînement"""
        print_section("Résumé de l'entraînement")
        print(f"Nombre total d'époques: {len(self.all_metrics['epochs'])}")
        if self.all_metrics['epochs']:
            final_metrics = self.all_metrics['epochs'][-1]
            print(f"Métriques finales: {final_metrics}")
        print(f"Fichier de métriques: {self.metrics_file}")


# ========== FONCTION PRINCIPALE ==========

def train_translation():
    """Fonction principale d'entraînement de la traduction Ewe-Français"""
    
    print_section("ENTRAÎNEMENT DU MODÈLE DE TRADUCTION EWE-FRANÇAIS")
    print(f"Date de début: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Modèle de base: {MODEL_NAME}")
    print(f"Source: {SRC_LANG} → Cible: {TGT_LANG}")
    
    # Créer le répertoire de sortie
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"✓ Répertoire de sortie créé: {OUTPUT_DIR}")
    
    # ========== 1. CHARGEMENT DU DATASET ==========
    print_section("1. Chargement du dataset")
    try:
        dataset = load_from_disk(DATASET_PATH)
        print(f"✓ Dataset chargé depuis: {DATASET_PATH}")
        print(f"  - Splits disponibles: {list(dataset.keys())}")
        for split_name in dataset.keys():
            print(f"  - {split_name}: {len(dataset[split_name])} exemples")
    except Exception as e:
        print(f"✗ Erreur lors du chargement du dataset: {e}")
        return
    
    # ========== 2. CHARGEMENT DU MODÈLE ET TOKENIZER ==========
    print_section("2. Chargement du modèle et du tokenizer")

    # Déterminer si un modèle local est disponible
    if BASE_MODEL_DIR.exists() and (BASE_MODEL_DIR / "config.json").exists():
        model_source = str(BASE_MODEL_DIR)
        print(f"Modèle local détecté, utilisation de: {model_source}")
    else:
        model_source = MODEL_NAME
        print(f"Aucun modèle local détecté, utilisation du modèle Hugging Face: {MODEL_NAME}")
        print("(Le premier téléchargement peut prendre plusieurs minutes, ce n'est pas un blocage.)")

    print("Chargement du tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_source,
            src_lang=SRC_LANG,
            tgt_lang=TGT_LANG,
        )
        tokenizer.src_lang = SRC_LANG
        tokenizer.tgt_lang = TGT_LANG
        print("✓ Tokenizer chargé")
    except Exception as e:
        # Si le tokenizer local est corrompu, on retombe sur le modèle distant
        if model_source != MODEL_NAME:
            print(f"⚠ Impossible de charger le tokenizer local ({e}), bascule sur le modèle Hugging Face: {MODEL_NAME}")
            model_source = MODEL_NAME
            tokenizer = AutoTokenizer.from_pretrained(
                model_source,
                src_lang=SRC_LANG,
                tgt_lang=TGT_LANG,
            )
            tokenizer.src_lang = SRC_LANG
            tokenizer.tgt_lang = TGT_LANG
            print("✓ Tokenizer chargé depuis Hugging Face")
        else:
            raise

    print("Chargement du modèle...")

    # Chemin de chargement simple et robuste (CPU uniquement, sans device_map ni meta tensors)
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_source,
            use_safetensors=True,
        )
    except Exception as e:
        if model_source != MODEL_NAME:
            print(f"⚠ Impossible de charger le modèle local ({e}), bascule sur le modèle Hugging Face: {MODEL_NAME}")
            model_source = MODEL_NAME
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_source,
                use_safetensors=True,
            )
        else:
            raise

    # Si on vient de télécharger depuis Hugging Face, on en garde une copie locale propre
    if model_source == MODEL_NAME:
        try:
            # Nettoyer une éventuelle ancienne copie corrompue
            if BASE_MODEL_DIR.exists():
                shutil.rmtree(BASE_MODEL_DIR)
            BASE_MODEL_DIR.mkdir(parents=True, exist_ok=True)
            print(f"Sauvegarde d'une copie locale du modèle de base dans: {BASE_MODEL_DIR}")
            model.save_pretrained(BASE_MODEL_DIR)
            tokenizer.save_pretrained(BASE_MODEL_DIR)
            print("✓ Modèle de base sauvegardé en local (utilisé automatiquement aux prochains lancements)")
        except Exception as e:
            print(f"⚠ Impossible de sauvegarder le modèle de base en local: {e}")

    # S'assurer que le modèle est sur le bon device (on force CPU pour éviter les crashes meta tensors)
    device = "cpu"
    print("Entraînement forcé sur CPU pour éviter les problèmes de meta tensors.")
    model.to(device)
    print("✓ Modèle chargé et déplacé sur CPU")
    
    # ========== 3. PRÉTRAITEMENT DES DONNÉES ==========
    print_section("3. Prétraitement des données")
    
    def preprocess_function(examples):
        """Tokenise les paires de phrases"""
        # Gérer les valeurs manquantes
        inputs = [str(ex) if ex is not None else "" for ex in examples["ee"]]
        targets = [str(ex) if ex is not None else "" for ex in examples["fr"]]
        
        # Tokeniser source et cible
        model_inputs = tokenizer(
            inputs,
            text_target=targets,
            max_length=MAX_LENGTH,
            truncation=True,
        )
        return model_inputs
    
    print("Tokenisation du dataset en cours...")
    tokenized_datasets = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenisation"
    )
    print("✓ Tokenisation terminée")
    
    # ========== 4. CONFIGURATION DES MÉTRIQUES ==========
    print_section("4. Configuration des métriques")
    
    metric = evaluate.load("sacrebleu")
    print("✓ Métrique BLEU chargée")
    
    def compute_metrics(eval_preds):
        """Calcule le score BLEU"""
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        
        # Décoder les prédictions
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        
        # Remplacer -100 dans les labels
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        
        # Post-traitement
        decoded_preds = [pred.strip() for pred in decoded_preds]
        decoded_labels = [[label.strip()] for label in decoded_labels]
        
        # Calculer le BLEU
        result = metric.compute(predictions=decoded_preds, references=decoded_labels)
        return {"bleu": result["score"]}
    
    # ========== 5. CONFIGURATION DE L'ENTRAÎNEMENT ==========
    print_section("5. Configuration de l'entraînement")

    # Adapter automatiquement le batch size en fonction du device pour éviter les OOM GPU
    if device == "cuda":
        effective_train_bs = min(TRAIN_BATCH_SIZE, 8)
        effective_eval_bs = min(EVAL_BATCH_SIZE, 8)
    else:
        effective_train_bs = TRAIN_BATCH_SIZE
        effective_eval_bs = EVAL_BATCH_SIZE

    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=effective_train_bs,
        per_device_eval_batch_size=effective_eval_bs,
        weight_decay=WEIGHT_DECAY,
        save_total_limit=SAVE_TOTAL_LIMIT,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        predict_with_generate=True,
        fp16=torch.cuda.is_available(),
        push_to_hub=False,
        logging_steps=10,
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="bleu",
        greater_is_better=True,
        disable_tqdm=False,
    )
    
    print(f"✓ Paramètres d'entraînement configurés:")
    print(f"  - Époques: {NUM_TRAIN_EPOCHS}")
    print(f"  - Learning rate: {LEARNING_RATE}")
    print(f"  - Batch size (train): {effective_train_bs}")
    print(f"  - Batch size (eval): {effective_eval_bs}")
    print(f"  - Device: {device}")
    print(f"  - FP16: {torch.cuda.is_available()}")
    
    # Data Collator
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    print("✓ Data collator configuré")
    
    # ========== 6. INITIALISATION DU TRAINER ==========
    print_section("6. Initialisation du Trainer")
    
    # Déterminer le split d'évaluation
    eval_split_name = "validation" if "validation" in tokenized_datasets else "test"
    
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets[eval_split_name],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[MetricsLoggingCallback(model_type="translation")],
    )
    
    print(f"✓ Trainer initialisé")
    print(f"  - Dataset d'entraînement: {len(tokenized_datasets['train'])} exemples")
    print(f"  - Dataset d'évaluation ({eval_split_name}): {len(tokenized_datasets[eval_split_name])} exemples")
    
    # ========== 7. ENTRAÎNEMENT ==========
    print_section("7. Démarrage de l'entraînement")
    
    try:
        trainer.train()
        print("\n✓ Entraînement terminé avec succès!")
    except Exception as e:
        print(f"\n✗ Erreur pendant l'entraînement: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # ========== 8. ÉVALUATION FINALE ==========
    print_section("8. Évaluation finale")
    
    try:
        print(f"Évaluation sur le split '{eval_split_name}'...")
        eval_results = trainer.evaluate()
        
        print("\n" + "─" * 80)
        print("RÉSULTATS D'ÉVALUATION:")
        print("─" * 80)
        for key, value in eval_results.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")
        print("─" * 80 + "\n")
        
        # Sauvegarder les résultats
        save_evaluation_results(
            dataset_name=eval_split_name,
            metrics=eval_results,
            model_type="translation"
        )
    except Exception as e:
        print(f"✗ Erreur pendant l'évaluation: {e}")
        import traceback
        traceback.print_exc()
    
    # ========== 9. SAUVEGARDE DU MODÈLE ==========
    print_section("9. Sauvegarde du modèle")
    
    try:
        print(f"Sauvegarde du modèle dans: {OUTPUT_DIR}")
        trainer.save_model(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)
        
        # Sauvegarder la configuration
        config_file = Path(OUTPUT_DIR) / "training_config.json"
        config_data = {
            "model_name": MODEL_NAME,
            "src_lang": SRC_LANG,
            "tgt_lang": TGT_LANG,
            "num_epochs": NUM_TRAIN_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "batch_size": TRAIN_BATCH_SIZE,
            "max_length": MAX_LENGTH,
            "training_date": datetime.now().isoformat(),
        }
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config_data, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Modèle sauvegardé: {OUTPUT_DIR}")
        print(f"✓ Configuration sauvegardée: {config_file}")
    except Exception as e:
        print(f"✗ Erreur pendant la sauvegarde: {e}")
        import traceback
        traceback.print_exc()
    
    # ========== 10. TEST RAPIDE ==========
    print_section("10. Test rapide du modèle")
    
    try:
        # Charger le modèle sauvegardé
        test_model = AutoModelForSeq2SeqLM.from_pretrained(OUTPUT_DIR)
        test_tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)
        test_model.to(device)
        
        # Exemples de test
        test_sentences = [
            "Mia dzɔ",  # Bonjour
            "Ŋutifafa nenɔ anyi",  # La paix soit avec vous
            "Aleke nèle?",  # Comment vas-tu?
        ]
        
        print("Exemples de traduction:")
        print("─" * 80)
        for sentence in tqdm(test_sentences, desc="Traduction de test"):
            inputs = test_tokenizer(sentence, return_tensors="pt").to(device)
            outputs = test_model.generate(**inputs, max_length=MAX_LENGTH)
            translation = test_tokenizer.decode(outputs[0], skip_special_tokens=True)
            print(f"  Ewe: {sentence}")
            print(f"  Français: {translation}")
            print()
        print("─" * 80)
    except Exception as e:
        print(f"⚠ Erreur pendant le test: {e}")
    
    # ========== FIN ==========
    print_section("ENTRAÎNEMENT TERMINÉ")
    print(f"Date de fin: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Modèle disponible dans: {OUTPUT_DIR}")
    print(f"Logs disponibles dans: {LOGS_DIR}")
    print("\n✓ Tout est terminé avec succès!\n")


# ========== POINT D'ENTRÉE ==========

if __name__ == "__main__":
    try:
        train_translation()
    except Exception as e:
        print(f"\n✗ ERREUR FATALE: {e}\n")
        import traceback
        traceback.print_exc()

