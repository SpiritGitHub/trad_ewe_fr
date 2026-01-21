# Système de Traduction Vocale Ewe-Français

> **Traduction vocale bidirectionnelle en temps réel entre l'Ewe et le Français**  
> Propulsé par l'intelligence artificielle (Whisper, NLLB-200) et une interface web moderne

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0+-green.svg)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📖 À Propos

Ce projet est un **système complet de traduction vocale** qui permet de traduire en temps réel entre l'Ewe (langue africaine parlée au Togo, Ghana, Bénin) et le Français. Il combine trois technologies d'IA de pointe :

1. **Reconnaissance vocale (STT)** - Transcrit la parole en texte
2. **Traduction neuronale** - Traduit le texte entre langues
3. **Synthèse vocale (TTS)** - Convertit le texte traduit en parole

Le système est accessible via une interface web intuitive et fonctionne dans les deux sens (Ewe → Français et Français → Ewe).

---

## ✨ Fonctionnalités

### 🎯 Fonctionnalités Principales

- ✅ **Traduction bidirectionnelle** : Ewe ↔ Français
- ✅ **Reconnaissance vocale multilingue** : Détection automatique de la langue
- ✅ **Traduction contextuelle** : Prend en compte le contexte conversationnel
- ✅ **Synthèse vocale** : Audio de haute qualité pour le Français
- ✅ **Interface web responsive** : Design moderne et intuitif
- ✅ **Historique des traductions** : Sauvegarde automatique dans SQLite

### 🤖 Technologies IA

| Module         | Technologie    | Description                                    |
| -------------- | -------------- | ---------------------------------------------- |
| **STT**        | OpenAI Whisper | Modèle fine-tuné sur l'Ewe ou modèle de base   |
| **Traduction** | NLLB-200       | Modèle multilingue fine-tuné pour Ewe-Français |
| **TTS**        | gTTS           | Synthèse vocale Google pour le Français        |

### 🏗️ Architecture Logicielle

- 🔹 **Architecture modulaire** : Code organisé en modules réutilisables
- 🔹 **Tests unitaires** : Suite complète de tests pour tous les modules
- 🔹 **Métriques d'évaluation** : WER, BLEU, chrF intégrés
- 🔹 **Documentation complète** : Guides techniques et utilisateur

---

## 🚀 Démarrage Rapide

### Prérequis

Avant de commencer, assurez-vous d'avoir installé :

- **Python 3.8 ou supérieur** ([Télécharger](https://www.python.org/downloads/))
- **FFmpeg** pour le traitement audio ([Guide d'installation](#installation-de-ffmpeg))
- **Git** pour cloner le projet

### Installation

**1. Cloner le dépôt**

```bash
git clone https://github.com/votre-username/trad-ewe-fr.git
cd trad-ewe-fr
```

**2. Créer un environnement virtuel** (recommandé)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

**3. Installer les dépendances**

```bash
pip install -r requirements.txt
```

> ⚠️ **Note** : L'installation peut prendre plusieurs minutes car certaines bibliothèques (PyTorch, Transformers) sont volumineuses.

**4. Lancer l'application**

```bash
python app.py
```

**5. Accéder à l'interface**

Ouvrez votre navigateur et allez à : **http://127.0.0.1:5000**

---

## 📋 Utilisation

### Interface Web

1. **Sélectionner la langue source** : Choisissez Ewe ou Français
2. **Cliquer sur le microphone** 🎤 pour commencer l'enregistrement
3. **Parler clairement** dans votre microphone
4. **Cliquer sur Stop** ⏹️ pour terminer l'enregistrement
5. **Résultats** :
   - Transcription de votre parole
   - Traduction dans la langue cible
   - Audio de la traduction (lecture automatique)

### Entraînement de Modèles Personnalisés (Optionnel)

Si vous disposez de vos propres données, vous pouvez améliorer la qualité :

**Préparation des données :**

```bash
python scripts/prepare_data.py
```

**Entraînement STT (Whisper) :**

```bash
python scripts/train_stt.py
```

**Entraînement Traduction (NLLB) :**

```bash
python scripts/train_translation.py
```

> 💡 **Conseil** : L'entraînement nécessite un GPU pour des performances optimales.

---

## 🛠️ Architecture

Le projet suit une architecture modulaire professionnelle :

```
trad/
├── 📄 app.py                    # Application Flask principale
├── 📄 requirements.txt          # Dépendances Python
├── 📄 README.md                 # Ce fichier
│
├── 📁 modules/                  # Modules métier (logique applicative)
│   ├── 📁 stt/                 # Speech-to-Text (Reconnaissance vocale)
│   │   ├── __init__.py
│   │   ├── loader.py           # Chargement du modèle Whisper
│   │   ├── inference.py        # Transcription audio
│   │   └── utils.py            # Utilitaires audio
│   │
│   ├── 📁 translation/         # Traduction bidirectionnelle
│   │   ├── __init__.py
│   │   ├── loader.py           # Chargement du modèle NLLB
│   │   ├── inference.py        # Logique de traduction
│   │   └── lang_map.py         # Mapping des codes langue
│   │
│   ├── 📁 tts/                 # Text-to-Speech (Synthèse vocale)
│   │   ├── __init__.py
│   │   ├── synthesis.py        # Génération audio
│   │   └── fallback.py         # Gestion des langues non supportées
│   │
│   ├── 📁 db/                  # Gestion de la base de données
│   │   ├── __init__.py
│   │   ├── models.py           # Schéma SQL
│   │   ├── crud.py             # Opérations CRUD
│   │   └── init_db.py          # Initialisation DB
│   │
│   └── 📁 evaluation/          # Métriques d'évaluation
│       ├── __init__.py
│       ├── wer.py              # Word Error Rate
│       ├── bleu.py             # BLEU Score
│       └── chrf.py             # chrF Score
│
├── 📁 scripts/                  # Scripts d'entraînement et préparation
│   ├── train_stt.py
│   ├── train_translation.py
│   ├── prepare_data.py
│   └── inspect_excel.py
│
├── 📁 tests/                    # Tests unitaires
│   ├── test_stt.py
│   ├── test_translation.py
│   ├── test_tts.py
│   └── test_db.py
│
├── 📁 docs/                     # Documentation technique
│   ├── technical_guide.md       # Guide d'architecture
│   ├── walkthrough.md           # Guide pas à pas
│   └── figures/                 # Diagrammes et images
│
├── 📁 models/                   # Modèles IA entraînés
│   ├── stt_ewe/                # Modèle STT fine-tuné
│   └── translation_ewe_fr/     # Modèle de traduction fine-tuné
│
├── 📁 data/                     # Datasets d'entraînement
├── 📁 database/                 # Base de données SQLite
├── 📁 static/                   # Fichiers statiques (CSS, JS)
│   ├── css/
│   ├── js/
│   └── outputs/                # Audios TTS générés
│
└── 📁 templates/                # Templates HTML
    └── index.html
```

---

## 📚 Documentation

### Guides Disponibles

| Document                                       | Description                                          |
| ---------------------------------------------- | ---------------------------------------------------- |
| [**Guide Technique**](docs/technical_guide.md) | Architecture détaillée, flux de données, modules     |
| [**Walkthrough**](docs/walkthrough.md)         | Guide pas à pas pour l'installation et l'utilisation |
| [**Tests**](tests/)                            | Suite de tests unitaires pour tous les modules       |

### Ressources Supplémentaires

- **Hugging Face Transformers** : https://huggingface.co/docs/transformers
- **OpenAI Whisper** : https://github.com/openai/whisper
- **NLLB-200** : https://github.com/facebookresearch/fairseq/tree/nllb

---

## 🧪 Tests

Le projet inclut une suite complète de tests unitaires :

```bash
# Installer pytest si nécessaire
pip install pytest

# Lancer tous les tests
python -m pytest tests/ -v

# Lancer des tests spécifiques
python -m pytest tests/test_stt.py -v
python -m pytest tests/test_translation.py -v
```

---

## 🔧 Dépannage

### Problèmes Courants

**❌ Erreur : "No module named 'transformers'"**

```bash
# Solution : Réinstaller les dépendances
pip install -r requirements.txt
```

**❌ Erreur FFmpeg / Audio**

```bash
# Vérifier l'installation de FFmpeg
ffmpeg -version

# Windows : Télécharger depuis https://ffmpeg.org/
# Linux : sudo apt-get install ffmpeg
# macOS : brew install ffmpeg
```

**❌ Modèles non trouvés**

Les modèles de base seront téléchargés automatiquement au premier lancement (nécessite une connexion Internet). Pour utiliser des modèles fine-tunés, placez-les dans :

- `models/stt_ewe/` pour le STT
- `models/translation_ewe_fr/` pour la traduction

---

## 🤝 Contribution

Les contributions sont les bienvenues ! Voici comment contribuer :

1. **Fork** le projet
2. **Créer une branche** : `git checkout -b feature/ma-fonctionnalite`
3. **Commiter** vos changements : `git commit -m 'Ajout de ma fonctionnalité'`
4. **Push** vers la branche : `git push origin feature/ma-fonctionnalite`
5. **Ouvrir une Pull Request**

### Standards de Code

- Respecter PEP 8 pour Python
- Ajouter des tests pour les nouvelles fonctionnalités
- Documenter les fonctions avec des docstrings

---

## 📄 Licence

Ce projet est sous licence **MIT**. Voir le fichier [LICENSE](LICENSE) pour plus de détails.

---

## 👥 Auteurs

- **Votre Nom** - _Développement initial_

---

## 🙏 Remerciements

- **OpenAI** pour le modèle Whisper
- **Meta AI** pour NLLB-200
- **Hugging Face** pour la bibliothèque Transformers
- La communauté open source

---

## 📞 Support

Pour toute question ou problème :

- 📧 Email : votre-email@example.com
- 💬 Issues : [GitHub Issues](https://github.com/votre-username/trad-ewe-fr/issues)
- 📖 Documentation : [docs/](docs/)

---

## 🗺️ Roadmap

### Version Actuelle (v1.0)

- ✅ Traduction bidirectionnelle Ewe-Français
- ✅ Interface web responsive
- ✅ Historique des traductions

### Prochaines Versions

- 🔜 Support de langues additionnelles
- 🔜 API REST publique
- 🔜 Application mobile
- 🔜 Mode hors-ligne
- 🔜 Amélioration des modèles avec plus de données

---

<div align="center">

**⭐ Si ce projet vous est utile, n'hésitez pas à lui donner une étoile sur GitHub ! ⭐**

</div>
