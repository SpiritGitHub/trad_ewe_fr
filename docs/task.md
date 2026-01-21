# Task List: Ewe-French Voice Translation System

- [x] **Project Setup**
  - [x] Initialize Flask project structure
  - [x] Create virtual environment setup (requirements.txt)
  - [x] Set up SQLite database schema (Handled in `modules/db.py`)

- [x] **Data & Training**
  - [x] Create `prepare_data.py` for local Ewe dataset (Excel + Folders) & Translation Manifest <!-- id: 11 -->
  - [x] Create `train_stt.py` for fine-tuning Whisper <!-- id: 12 -->
  - [x] Create `train_translation.py` for fine-tuning NLLB <!-- id: 13 -->

- [x] **Backend Development**
  - [x] Implement STT Module (Whisper/Wav2Vec2) <!-- id: 1 -->
  - [x] Implement Translation Module (NLLB) <!-- id: 2 -->
  - [x] Implement TTS Module (gTTS/Coqui) <!-- id: 3 -->
  - [x] Create Flask routes (API endpoints for audio processing) <!-- id: 4 -->

- [x] **Frontend Development**
  - [x] Design UI (HTML/CSS) with "Premium" aesthetic <!-- id: 5 -->
  - [x] Implement Audio Recording (Web Audio API) <!-- id: 6 -->
  - [x] Connect Frontend to Backend API <!-- id: 7 -->

- [x] **Refinement & Alignment**
  - [x] Align `prepare_data.py` with specific data sources (`data/Ewe`, `data/ewe2`, `manifest_ewe_fr_bitext.tsv`)
  - [x] Update DB schema with `session_id`
  - [x] Refine STT/TTS module interfaces

- [ ] **Integration & Verification**
  - [ ] Run `prepare_data.py` to generate datasets (STT & Translation)
  - [ ] Run `train_stt.py` (User Action)
  - [ ] Run `train_translation.py` (User Action)
  - [ ] Run `app.py` and test end-to-end
