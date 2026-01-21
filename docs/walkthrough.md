# Walkthrough : Guide Pas à Pas

> **Guide complet pour installer, configurer et utiliser le système de traduction vocale**

---

## Table des Matières

1. [Prérequis](#1-prérequis)
2. [Installation](#2-installation)
3. [Configuration Initiale](#3-configuration-initiale)
4. [Utilisation Basique](#4-utilisation-basique)
5. [Entraînement des Modèles](#5-entraînement-des-modèles)
6. [Utilisation Avancée](#6-utilisation-avancée)
7. [Dépannage](#7-dépannage)

---

## 1. Prérequis

Avant de commencer, assurez-vous d'avoir les éléments suivants installés sur votre système.

### 1.1. Python

**Version requise** : Python 3.8 ou supérieur

**Vérifier l'installation** :

```bash
python --version
# ou
python3 --version
```

**Installation** :

- Windows : [python.org/downloads](https://www.python.org/downloads/)
- Linux : `sudo apt-get install python3 python3-pip`
- macOS : `brew install python3`

### 1.2. Git

**Vérifier l'installation** :

```bash
git --version
```

**Installation** :

- Windows : [git-scm.com](https://git-scm.com/)
- Linux : `sudo apt-get install git`
- macOS : `brew install git`

### 1.3. FFmpeg

FFmpeg est **essentiel** pour le traitement audio.

**Vérifier l'installation** :

```bash
ffmpeg -version
```

**Installation** :

**Windows** :

1. Télécharger depuis [ffmpeg.org/download.html](https://ffmpeg.org/download.html)
2. Extraire dans `C:\ffmpeg`
3. Ajouter `C:\ffmpeg\bin` au PATH système

**Linux** :

```bash
sudo apt-get update
sudo apt-get install ffmpeg
```

**macOS** :

```bash
brew install ffmpeg
```

---

## 2. Installation

### 2.1. Cloner le Projet

```bash
git clone https://github.com/SpiritGitHub/trad_ewe_fr.git
cd trad_ewe_fr
```

### 2.2. Créer un Environnement Virtuel

**Pourquoi ?** Pour isoler les dépendances du projet.

**Windows** :

```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/macOS** :

```bash
python3 -m venv venv
source venv/bin/activate
```

Vous devriez voir `(venv)` au début de votre invite de commande.

### 2.3. Installer les Dépendances

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

⏱️ **Durée estimée** : 5-10 minutes (dépend de la connexion internet)

**Dépendances principales** :

- Flask (serveur web)
- PyTorch (deep learning)
- Transformers (modèles Hugging Face)
- Librosa (traitement audio)
- gTTS (synthèse vocale)

---

## 3. Configuration Initiale

### 3.1. Structure des Dossiers

Le projet crée automatiquement les dossiers nécessaires. Vérifiez leur présence :

```bash
# Vérifier la structure
ls -la  # Linux/macOS
dir     # Windows
```

Dossiers importants :

- `data/` - Datasets d'entraînement
- `models/` - Modèles entraînés (créés après entraînement)
- `database/` - Base SQLite (créée automatiquement)
- `static/outputs/` - Audio TTS générés

### 3.2. Première Exécution

Lancez l'application pour la première fois :

```bash
python app.py
```

**Ce qui se passe** :

1. Initialisation de la base de données SQLite
2. Téléchargement automatique des modèles de base (si modèles fine-tunés absents)
3. Démarrage du serveur Flask sur `http://127.0.0.1:5000`

**Accéder à l'interface** :
Ouvrez votre navigateur : **http://127.0.0.1:5000**

---

## 4. Utilisation Basique

### 4.1. Interface Utilisateur

L'interface web comporte :

- **Sélecteur de langue source** : Ewe ou Français
- **Bouton microphone** 🎤 : Pour enregistrer
- **Zone de résultats** : Affiche transcription, traduction, et audio

### 4.2. Effectuer une Traduction

**Étape par étape** :

1. **Choisir la langue** que vous allez parler (Ewe ou Français)

2. **Autoriser le microphone** (le navigateur demandera la permission)

3. **Cliquer sur le bouton microphone** 🎤
   - Le bouton devient rouge quand l'enregistrement est actif

4. **Parler clairement** dans votre microphone
   - Exemple en Ewe : "Ŋdi na wo"
   - Exemple en Français : "Bonjour"

5. **Cliquer sur Stop** ⏹️ pour terminer

6. **Patienter** pendant le traitement (quelques secondes)

7. **Voir les résultats** :
   - **Transcription** : Ce que vous avez dit (texte)
   - **Traduction** : Le texte traduit
   - **Audio** : Écoute automatique de la traduction

### 4.3. Consulter l'Historique

Toutes vos traductions sont sauvegardées automatiquement.

**Accéder à l'historique** :

- Cliquer sur le bouton "Historique" dans l'interface
- Ou aller à : `http://127.0.0.1:5000/history`

---

## 5. Entraînement des Modèles

### Pourquoi Entraîner ?

Les modèles de base sont généralistes. L'entraînement sur vos propres données :

- Améliore la précision pour l'Ewe
- Réduit le taux d'erreur
- Adapte le système à votre dialecte/domaine

### 5.1. Préparer les Données

**Placer vos données** dans le dossier `data/` :

**Pour STT (Reconnaissance vocale)** :
vous pouvez choisire entre les deux

```
data/
├── Ewe/
│   ├── selected transcribed audios.xlsx  # Transcriptions
│   └── audios/                           # Fichiers WAV
└── ewe2/
    ├── audio1.wav
    ├── audio1.txt                        # Transcription
    ├── audio2.wav
    └── audio2.txt
```

**Pour Traduction** :

```
data/
└── manifest_ewe_fr_bitext.tsv            # Paires Ewe-Français
```

**Format TSV** :

```
ewe_text	french_text
Woezɔ nyuie	Bonne journée
Akpe na wò	Merci
```

### 5.2. Lancer la Préparation

```bash
python scripts/prepare_data.py
```

**Ce qui se passe** :

- Scan des dossiers `data/`
- Création de datasets Hugging Face optimisés
- Sauvegarde dans `data/processed_dataset/`

⏱️ **Durée** : Variable selon volume de données (quelques minutes à plusieurs heures)

### 5.3. Entraîner le Modèle STT

```bash
python scripts/train_stt.py
```

**Paramètres importants** dans le script :

```python
training_args = Seq2SeqTrainingArguments(
    output_dir="models/stt_ewe",           # Où sauvegarder
    num_train_epochs=10,                   # Nombre d'époques
    per_device_train_batch_size=8,         # Taille de batch
    learning_rate=1e-5,                    # Taux d'apprentissage
    ...
)
```

⏱️ **Durée** :

- CPU : Plusieurs heures à plusieurs jours
- GPU (NVIDIA) : 1-4 heures (selon données)

**Résultats** :

- Modèle sauvegardé dans `models/stt_ewe/`
- Logs d'entraînement dans la console et `logs/`

### 5.4. Entraîner le Modèle de Traduction

```bash
python scripts/train_translation.py
```

Même principe que pour le STT.

**Résultats** :

- Modèle dans `models/translation_ewe_fr/`

### 5.5. Utiliser les Modèles Entraînés

L'application détecte automatiquement les modèles dans `models/`. Au prochain lancement :

```bash
python app.py
```

Le système utilisera vos modèles fine-tunés au lieu des modèles de base !

---

## 6. Utilisation Avancée

### 6.1. Exécuter les Tests

```bash
# Tous les tests
python -m pytest tests/ -v

# Test spécifique
python -m pytest tests/test_stt.py -v
```

### 6.2. Évaluer les Modèles

```python
from modules.evaluation import calculate_wer, calculate_bleu

# WER pour STT
reference = "Woezɔ nyuie"
hypothesis = "Wozo nyuie"
wer = calculate_wer(reference, hypothesis)
print(f"WER: {wer:.2%}")

# BLEU pour traduction
references = ["Bonne journée"]
hypothesis = "Bonne journée"
bleu = calculate_bleu(references, hypothesis)
print(f"BLEU: {bleu:.2f}")
```

### 6.3. Mode Production ( Pas disonible fait mais prevu)

Pour un déploiement en production :

**Utiliser Gunicorn** (serveur WSGI production) :

```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:8000 app:app
```

**Avec Nginx** (reverse proxy) :

```nginx
server {
    listen 80;
    server_name votre-domaine.com;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
    }
}
```

---

## 7. Dépannage

### Problème 1 : Erreur "No module named 'transformers'"

**Cause** : Dépendances non installées

**Solution** :

```bash
pip install -r requirements.txt
```

### Problème 2 : Erreur FFmpeg

**Symptôme** :

```
FileNotFoundError: [Errno 2] No such file or directory: 'ffmpeg'
```

**Solution** :

1. Installer FFmpeg (voir [section 1.3](#13-ffmpeg))
2. Vérifier PATH : `echo $PATH` (Linux/macOS) ou `echo %PATH%` (Windows)
3. Redémarrer le terminal après installation

### Problème 3 : Modèle non trouvé

**Symptôme** :

```
Fine-tuned model not found. Using base Whisper model.
```

**Ce n'est pas une erreur !** Le système utilise le modèle de base.

**Pour utiliser un modèle fine-tuné** :

1. Entraîner le modèle (voir [section 5](#5-entraînement-des-modèles))
2. Ou télécharger un modèle pré-entraîné et le placer dans `models/`

### Problème 4 : Microphone ne fonctionne pas

**Causes possibles** :

- Permission microphone refusée dans le navigateur
- HTTPS requis (certains navigateurs)
- Microphone occupé par une autre application

**Solutions** :

1. Autoriser l'accès au micro dans les paramètres du navigateur
2. Utiliser `localhost` ou HTTPS
3. Fermer les autres applications utilisant le micro

### Problème 5 : Out of Memory (OOM) pendant l'entraînement

**Symptôme** :

```
RuntimeError: CUDA out of memory
```

**Solutions** :

1. Réduire `per_device_train_batch_size` dans les scripts d'entraînement
2. Utiliser un modèle plus petit (`whisper-tiny` au lieu de `whisper-base`)
3. Ajouter du swap (Linux) ou fermer les autres applications

---

## Ressources Complémentaires

### Documentation

- [README.md](../README.md) - Vue d'ensemble du projet
- [Guide Technique](technical_guide.md) - Architecture détaillée

### Tutoriels Externes

- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Flask Mega-Tutorial](https://blog.miguelgrinberg.com/post/the-flask-mega-tutorial-part-i-hello-world)
- [Whisper Documentation](https://github.com/openai/whisper)

### Communauté

- GitHub Issues : Pour signaler des bugs
- Discussions : Pour poser des questions

---

## Prochaines Étapes

Maintenant que votre système fonctionne :

1. ✅ **Collecter plus de données** pour améliorer la qualité
2. ✅ **Entraîner régulièrement** avec les nouvelles données
3. ✅ **Évaluer les performances** avec les métriques WER/BLEU
4. ✅ **Partager avec la communauté** vos améliorations !

---

**Bon courage avec votre système de traduction vocale ! 🎉**
