from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import uuid
import time
from modules.stt import STTModule
from modules.translation import TranslationModule
from modules.tts import TTSModule
from modules.db import init_db, log_interaction, get_history
from modules.logging_utils import log_translation_operation

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Initialize Modules
stt = STTModule()
translator = TranslationModule()
tts = TTSModule()
init_db()

# Global session storage (in-memory for simplicity)
SESSIONS = {}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process_audio', methods=['POST'])
def process_audio():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400
    
    audio_file = request.files['audio']
    source_lang_input = request.form.get('source_lang', 'auto') # 'ewe' or 'fra' or 'auto'
    
    # Generate Session ID (or get from cookie if we implemented that, but random UUID per request is fine for logging)
    # For context, we need a persistent session_id from the frontend.
    # Let's assume the frontend sends a 'session_id' in form data, or we create one.
    # If the frontend doesn't send one, we create a new one, but then context won't work across requests.
    # We need to update frontend to send session_id. For now, let's look for it in form.
    session_id = request.form.get('session_id')
    if not session_id:
        session_id = str(uuid.uuid4())
        
    # Initialize session context if needed
    if session_id not in SESSIONS:
        SESSIONS[session_id] = {
            'last_transcription': "",
            'last_translation': ""
        }
    
    previous_context = SESSIONS[session_id]['last_transcription']

    # Save audio
    filename = f"{uuid.uuid4()}.wav"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    audio_file.save(filepath)
    
    # Start timing for logging
    start_time = time.time()
    
    # 1. STT (with context)
    stt_start = time.time()
    stt_result = stt.transcribe(filepath, previous_text=previous_context)
    transcription = stt_result['text']
    detected_lang = stt_result['language']
    stt_time = time.time() - stt_start
    
    # Update context
    SESSIONS[session_id]['last_transcription'] = transcription
    
    # Determine source language if auto
    if source_lang_input == 'auto':
        source_lang = detected_lang if detected_lang != 'auto' else 'ewe' # Default fallback
    else:
        source_lang = source_lang_input

    # 2. Translation (with context)
    target_lang = 'fra' if source_lang == 'ewe' else 'ewe'
    translation_start = time.time()
    # We could also pass previous translation as context if needed
    translation = translator.translate(transcription, source_lang, target_lang, context_text=previous_context)
    translation_time = time.time() - translation_start
    
    # Update translation context
    SESSIONS[session_id]['last_translation'] = translation
    
    # 3. TTS
    tts_start = time.time()
    output_audio_path = tts.synthesize(translation, target_lang)
    tts_time = time.time() - tts_start
    
    # Calculate total time
    total_time = time.time() - start_time
    
    # 4. Log to DB
    log_interaction(source_lang, target_lang, transcription, translation, filepath, session_id)
    
    # 5. Log operation with timing metrics
    log_translation_operation(
        source_lang=source_lang,
        target_lang=target_lang,
        source_text=transcription,
        translated_text=translation,
        stt_time=stt_time,
        translation_time=translation_time,
        tts_time=tts_time,
        total_time=total_time
    )
    
    response = {
        'transcription': transcription,
        'translation': translation,
        'audio_url': f"/outputs/{os.path.basename(output_audio_path)}" if output_audio_path else None,
        'source_audio_url': f"/uploads/{filename}",
        'source_lang': source_lang,
        'target_lang': target_lang
    }
    
    return jsonify(response)

@app.route('/outputs/<filename>')
def serve_output(filename):
    return send_from_directory(OUTPUT_FOLDER, filename)

@app.route('/uploads/<filename>')
def serve_upload(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

@app.route('/history')
def history():
    rows = get_history()
    return jsonify(rows)

if __name__ == '__main__':
    app.run(debug=True)
