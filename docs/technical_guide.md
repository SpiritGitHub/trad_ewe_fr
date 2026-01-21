# Guide Technique : Système de Traduction Vocale Ewe-Français

> **Documentation technique complète de l'architecture, des modules et du flux de données**

---

## Table des Matières

1. [Vue d'Ensemble](#1-vue-densemble)
2. [Stack Technique](#2-stack-technique)
3. [Architecture du Projet](#3-architecture-du-projet)
4. [Modules Détaillés](#4-modules-détaillés)
5. [Flux de Données](#5-flux-de-données)
6. [Préparation et Entraînement](#6-préparation-et-entraînement)
7. [Base de Données](#7-base-de-données)
8. [Tests et Évaluation](#8-tests-et-évaluation)
9. [Maintenance et Extension](#9-maintenance-et-extension)

---

## 1. Vue d'Ensemble

Le système de traduction vocale Ewe-Français est une application web full-stack qui combine plusieurs modèles d'intelligence artificielle pour offrir une traduction vocale bidirectionnelle en temps réel.

### Fonctionnement Global

```
Audio Utilisateur → [STT] → Texte → [Traduction] → Texte Traduit → [TTS] → Audio Traduit
```

### Composants Principaux

| Composant           | Technologie               | Rôle                                 |
| ------------------- | ------------------------- | ------------------------------------ |
| **Frontend**        | HTML5 + CSS3 + JavaScript | Interface utilisateur, capture audio |
| **Backend**         | Python + Flask            | API REST, orchestration des modèles  |
| **STT**             | OpenAI Whisper            | Reconnaissance vocale                |
| **Traduction**      | Meta NLLB-200             | Traduction neuronale                 |
| **TTS**             | Google TTS (gTTS)         | Synthèse vocale                      |
| **Base de Données** | SQLite                    | Persistance des traductions          |

---

## 2. Stack Technique

### Backend

- **Langage** : Python 3.8+
- **Framework Web** : Flask 3.0+
- **Machine Learning** :
  - PyTorch 2.0+
  - Transformers (Hugging Face)
  - Librosa (traitement audio)
  - jiwer, sacrebleu (métriques)

### Frontend

- **HTML5** : Structure sémantique
- **CSS3** : Design responsive moderne
- **JavaScript** :
  - Web Audio API pour la capture
  - Fetch API pour les requêtes
  - Manipulation DOM

### Base de Données

- **SQLite** : Base relationnelle légère
- **ORM** : SQL natif (simple et direct)

---

## 3. Architecture du Projet

### Structure des Répertoires

```
f:/trad/
│
├── 📄 app.py                           # Point d'entrée Flask
├── 📄 requirements.txt                 # Dépendances Python
│
├── 📁 modules/                         # Modules métier (Business Logic)
│   ├── 📁 stt/                        # Speech-to-Text
│   │   ├── __init__.py                # Exports du module
│   │   ├── loader.py                  # Chargement du modèle Whisper
│   │   ├── inference.py               # Classe STTModule (transcription)
│   │   └── utils.py                   # Prétraitement audio
│   │
│   ├── 📁 translation/                # Traduction
│   │   ├── __init__.py                # Exports du module
│   │   ├── loader.py                  # Chargement du modèle NLLB
│   │   ├── inference.py               # Classe TranslationModule
│   │   └── lang_map.py                # Mapping codes langue (ewe_Latn, fra_Latn)
│   │
│   ├── 📁 tts/                        # Text-to-Speech
│   │   ├── __init__.py                # Exports du module
│   │   ├── synthesis.py               # Classe TTSModule (génération audio)
│   │   └── fallback.py                # Gestion langues non supportées
│   │
│   ├── 📁 db/                         # Base de données
│   │   ├── __init__.py                # Exports du module
│   │   ├── models.py                  # Schéma SQL
│   │   ├── crud.py                    # Opérations CRUD
│   │   └── init_db.py                 # Initialisation DB
│   │
│   └── 📁 evaluation/                 # Métriques d'évaluation
│       ├── __init__.py
│       ├── wer.py                     # Word Error Rate
│       ├── bleu.py                    # BLEU Score
│       └── chrf.py                    # chrF Score
│
├── 📁 scripts/                         # Scripts d'entraînement
│   ├── train_stt.py                   # Entraînement STT (Whisper)
│   ├── train_translation.py           # Entraînement traduction (NLLB)
│   ├── prepare_data.py                # Préparation des datasets
│   └── inspect_excel.py               # Inspection des données
│
├── 📁 tests/                           # Tests unitaires
│   ├── __init__.py
│   ├── test_stt.py
│   ├── test_translation.py
│   ├── test_tts.py
│   └── test_db.py
│
├── 📁 docs/                            # Documentation
│   ├── technical_guide.md             # Ce guide
│   ├── walkthrough.md                 # Guide utilisateur
│   └── figures/                       # Diagrammes
│
├── 📁 models/                          # Modèles entraînés
│   ├── stt_ewe/                       # Modèle STT fine-tuné
│   │   ├── config.json
│   │   ├── pytorch_model.bin
│   │   └── tokenizer/
│   └── translation_ewe_fr/            # Modèle traduction fine-tuné
│       ├── config.json
│       ├── pytorch_model.bin
│       └── tokenizer/
│
├── 📁 data/                            # Datasets
│   ├── Ewe/                           # Données audio Ewe
│   └── processed_dataset/             # Datasets préparés
│
├── 📁 database/                        # SQLite
│   └── translations.db
│
├── 📁 static/                          # Fichiers statiques
│   ├── css/
│   ├── js/
│   └── outputs/                       # Audio TTS générés
│
└── 📁 templates/                       # Templates HTML
    └── index.html
```

---

## 4. Modules Détaillés

### 4.1. Module STT (Speech-to-Text)

**Localisation** : `modules/stt/`

#### Composants

**`loader.py`** - Chargement du modèle

```python
def load_stt_model(model_path="models/stt_ewe"):
    - Charge le modèle fine-tuné si disponible
    - Fallback sur openai/whisper-base
    - Retourne: dict avec processor, model, device
```

**`inference.py`** - Transcription

```python
class STTModule:
    def __init__(self, model_path): ...
    def transcribe(self, audio_path, previous_text=None):
        - Charge l'audio avec librosa (16kHz)
        - Transcrit avec Whisper
        - Retourne: {'language': 'ewe', 'text': '...'}
```

**`utils.py`** - Utilitaires

```python
def load_audio(audio_path, sampling_rate=16000): ...
def preprocess_audio(audio, target_length=None): ...
```

#### Workflow

1. Chargement du modèle Whisper (fine-tuné ou base)
2. Chargement de l'audio (WAV, MP3, etc.)
3. Rééchantillonnage à 16kHz
4. Conversion en features avec `WhisperProcessor`
5. Génération de la transcription
6. Retour du texte et de la langue détectée

---

### 4.2. Module Translation

**Localisation** : `modules/translation/`

#### Composants

**`loader.py`** - Chargement du modèle

```python
def load_translation_model(model_path, device):
    - Charge NLLB fine-tuné ou base
    - Gère le tokenizer
    - Support CPU/GPU
```

**`inference.py`** - Traduction

```python
class TranslationModule:
    def translate(self, text, src_lang, tgt_lang, context_text=None):
        - Mappe les codes langue (ewe → ewe_Latn)
        - Traduction avec contexte si fourni
        - Retourne: str (texte traduit)
```

**`lang_map.py`** - Mapping des langues

```python
LANGUAGE_CODES = {
    'ewe': 'ewe_Latn',
    'fra': 'fra_Latn',
    ...
}
```

#### Traduction Contextuelle

Le module supporte la traduction contextuelle :

- Concatène le contexte précédent avec le nouveau texte
- Traduit l'ensemble
- Extrait uniquement la nouvelle traduction
- Améliore la cohérence dans les conversations

---

### 4.3. Module TTS (Text-to-Speech)

**Localisation** : `modules/tts/`

#### Composants

**`synthesis.py`** - Génération audio

```python
class TTSModule:
    def synthesize(self, text, lang='fra'):
        - Utilise gTTS pour le français
        - Fallback pour l'Ewe (non supporté par gTTS)
        - Sauvegarde en MP3 dans outputs/
        - Retourne: chemin du fichier audio
```

**`fallback.py`** - Gestion des échecs

```python
def fallback_text_display(text): ...
def get_silence_audio(duration): ...
```

#### Limitations

- gTTS ne supporte pas l'Ewe nativement
- Fallback : affichage textuel ou utilisation d'une langue proche
- Alternative future : Coqui TTS avec modèle Ewe personnalisé

---

### 4.4. Module Database

**Localisation** : `modules/db/`

#### Schéma (`models.py`)

```sql
CREATE TABLE interactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT,
    source_language TEXT,
    target_language TEXT,
    transcription TEXT,
    translation TEXT,
    audio_path TEXT,
    session_id TEXT
);
```

#### Opérations CRUD (`crud.py`)

```python
def log_interaction(source_lang, target_lang, transcription, translation, audio_path, session_id):
    # Enregistre une interaction

def get_history(limit=100):
    # Récupère l'historique
```

---

### 4.5. Module Evaluation

**Localisation** : `modules/evaluation/`

#### Métriques Disponibles

**WER (Word Error Rate)** - `wer.py`

- Mesure la qualité du STT
- Taux d'erreur au niveau du mot
- Utilise la bibliothèque `jiwer`

**BLEU Score** - `bleu.py`

- Mesure la qualité de traduction
- Comparaison avec référence humaine
- Utilise `sacrebleu`

**chrF Score** - `chrf.py`

- Métrique au niveau caractère
- Meilleure pour langues morphologiquement riches
- Utilise `sacrebleu`

---

## 5. Flux de Données

### 5.1. Flux Principal (Traduction Vocale)

![Diagramme de séquence - Flux de traduction vocale](figures/sequence_diagram.png)

_Flux complet de la traduction vocale du clic utilisateur jusqu'à la lecture audio_

### 5.2. Détail des Étapes

1. **Capture Audio** (Frontend)
   - `navigator.mediaDevices.getUserMedia()` pour accès micro
   - Enregistrement avec MediaRecorder
   - Conversion en Blob WAV

2. **Envoi Backend**
   - FormData avec fichier audio + metadata
   - Route: `POST /process_audio`

3. **Traitement Backend**

   ```python
   # 1. STT
   stt_result = stt.transcribe(audio_path)

   # 2. Traduction
   translation = translator.translate(
       stt_result['text'],
       src_lang='ewe',
       tgt_lang='fra'
   )

   # 3. TTS
   audio_path = tts.synthesize(translation, lang='fra')

   # 4. Log DB
   log_interaction(...)

   # 5. Réponse JSON
   return jsonify({
       'transcription': stt_result['text'],
       'translation': translation,
       'audio_url': f'/outputs/{filename}'
   })
   ```

4. **Affichage Frontend**
   - Mise à jour du DOM
   - Lecture audio automatique

---

## 6. Préparation et Entraînement

### 6.1. Préparation des Données (`scripts/prepare_data.py`)

#### Sources de Données

1. **Pour STT (Ewe → Texte)**
   - `data/Ewe/selected transcribed audios.xlsx`
   - `data/ewe2/*.wav` + `*.txt`

2. **Pour Traduction (Ewe ↔ Français)**
   - `data/manifest_ewe_fr_bitext.tsv`

#### Processus

```python
# 1. Charger les données brutes
df = pd.read_excel('data/Ewe/selected transcribed audios.xlsx')

# 2. Créer un dataset Hugging Face
dataset = Dataset.from_dict({
    'audio': audio_paths,
    'transcription': texts
})

# 3. Ajouter la feature Audio
dataset = dataset.cast_column('audio', Audio(sampling_rate=16000))

# 4. Sauvegarder
dataset.save_to_disk('data/processed_dataset_stt')
```

---

### 6.2. Entraînement STT (`scripts/train_stt.py`)

```python
from transformers import WhisperForConditionalGeneration, Seq2SeqTrainer

# Charger le modèle de base
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")

# Configuration Seq2SeqTrainingArguments
training_args = Seq2SeqTrainingArguments(
    output_dir="models/stt_ewe",
    per_device_train_batch_size=8,
    learning_rate=1e-5,
    num_train_epochs=10,
    ...
)

# Entraîneur
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
)

# Entraîner
trainer.train()
```

---

### 6.3. Entraînement Traduction (`scripts/train_translation.py`)

```python
from transformers import AutoModelForSeq2SeqLM, Seq2SeqTrainer

# Charger NLLB
model = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M")

# Fine-tuning sur dataset Ewe-Français
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
)

trainer.train()
model.save_pretrained("models/translation_ewe_fr")
```

---

## 7. Base de Données

### Structure

- **Fichier** : `database/translations.db`
- **Type** : SQLite
- **Taille typique** : Légère (quelques MB)

### Initialisation

```python
from modules.db import init_db
init_db()  # Crée la table si elle n'existe pas
```

### Requêtes Exemple

```python
# Enregistrer une traduction
log_interaction(
    source_lang='ewe',
    target_lang='fra',
    transcription='Woezɔ nyuie',
    translation='Bonne journée',
    audio_path='uploads/abc123.wav',
    session_id='session-uuid'
)

# Récupérer l'historique
history = get_history(limit=50)
for row in history:
    print(row)  # (id, timestamp, source_lang, ...)
```

---

## 8. Tests et Évaluation

### Tests Unitaires (`tests/`)

```bash
# Lancer tous les tests
python -m pytest tests/ -v

# Test spécifique
python -m pytest tests/test_stt.py::TestSTTModule::test_module_initialization -v
```

### Métriques d'Évaluation

```python
from modules.evaluation import calculate_wer, calculate_bleu

# WER pour STT
wer_score = calculate_wer(reference="texte de référence", hypothesis="texte transcrit")

# BLEU pour traduction
bleu_score = calculate_bleu(references=["référence"], hypothesis="traduction")
```

---

## 9. Maintenance et Extension

### Ajouter une Nouvelle Langue

1. **Mise à jour du mapping** (`modules/translation/lang_map.py`)

   ```python
   LANGUAGE_CODES = {
       'ewe': 'ewe_Latn',
       'fra': 'fra_Latn',
       'eng': 'eng_Latn',  # Nouvelle langue
   }
   ```

2. **Frontend** : Ajouter l'option dans `templates/index.html`

3. **Données** : Collecter dataset pour la nouvelle langue

### Améliorer les Modèles

1. Ajouter plus de données dans `data/`
2. Relancer `scripts/prepare_data.py`
3. Relancer les scripts d'entraînement
4. Évaluer avec les métriques

### Déploiement Production (voici ce qui est prevu)

- **Web Server** : Gunicorn ou uWSGI
- **Reverse Proxy** : Nginx
- **HTTPS** : Let's Encrypt
- **Base de données** : Migrer vers PostgreSQL si volume élevé

---

## Annexes

### Ressources Externes

- [Transformers Documentation](https://huggingface.co/docs/transformers)
- [Whisper Paper](https://arxiv.org/abs/2212.04356)
- [NLLB Paper](https://arxiv.org/abs/2207.04672)
- [Flask Documentation](https://flask.palletsprojects.com/)

### Contact

Pour questions techniques : voir [README.md](../README.md#support)

---

**Dernière mise à jour** : Janvier 2026  
**Version** : 1.0
