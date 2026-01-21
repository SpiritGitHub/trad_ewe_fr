let mediaRecorder;
let audioChunks = [];
let isRecording = false;
let currentLang = null;
let recordingInterval = null;
const CHUNK_DURATION = 3000; // 3 seconds
// Simple session ID generation
const SESSION_ID = Date.now().toString(36) + Math.random().toString(36).substr(2);

async function toggleRecording(lang) {
    const btn = document.getElementById(`btn-${lang}`);
    const otherLang = lang === 'ewe' ? 'fra' : 'ewe';
    const otherBtn = document.getElementById(`btn-${otherLang}`);

    if (isRecording) {
        if (currentLang !== lang) return; // Ignore clicks on other mic
        stopRecordingLoop();
        btn.classList.remove('recording');
        btn.querySelector('.label').textContent = lang === 'ewe' ? 'Speak Ewe' : 'Parler Français';
        isRecording = false;
        currentLang = null;
        otherBtn.disabled = false;
    } else {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            isRecording = true;
            currentLang = lang;
            btn.classList.add('recording');
            btn.querySelector('.label').textContent = 'Stop';
            otherBtn.disabled = true;
            
            // Clear empty state if it's the first message
            const log = document.getElementById('conversation-log');
            if (log.querySelector('.empty-state')) {
                log.innerHTML = '';
            }

            startRecordingSegment(stream, lang);
        } catch (err) {
            console.error("Error accessing microphone:", err);
            alert("Could not access microphone.");
        }
    }
}

function startRecordingSegment(stream, lang) {
    if (!isRecording) return;

    mediaRecorder = new MediaRecorder(stream);
    audioChunks = [];

    mediaRecorder.addEventListener("dataavailable", event => {
        audioChunks.push(event.data);
    });

    mediaRecorder.addEventListener("stop", () => {
        const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
        if (audioBlob.size > 0) {
            sendAudio(audioBlob, lang);
        }
        // If still recording, start next segment immediately
        if (isRecording) {
            startRecordingSegment(stream, lang);
        } else {
            // Stop all tracks to release mic when fully stopped
            stream.getTracks().forEach(track => track.stop());
        }
    });

    mediaRecorder.start();

    // Stop this segment after CHUNK_DURATION
    setTimeout(() => {
        if (mediaRecorder && mediaRecorder.state === "recording") {
            mediaRecorder.stop();
        }
    }, CHUNK_DURATION);
}

function stopRecordingLoop() {
    if (mediaRecorder && mediaRecorder.state === "recording") {
        mediaRecorder.stop();
    }
    // isRecording flag will prevent next segment from starting
}

async function sendAudio(blob, sourceLang) {
    const formData = new FormData();
    formData.append("audio", blob);
    formData.append("source_lang", sourceLang);
    formData.append("session_id", SESSION_ID);

    // Create a temporary placeholder bubble? 
    // For now, just wait for response to avoid UI flickering with empty bubbles
    
    try {
        const response = await fetch("/process_audio", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (data.error) {
            console.error("Server Error:", data.error);
            return;
        }

        // Only append if there is actual text (ignore silence/empty)
        if (data.transcription && data.transcription.trim().length > 0) {
            appendMessage(data);
        }

    } catch (err) {
        console.error("API Error:", err);
    }
}

function appendMessage(data) {
    const log = document.getElementById('conversation-log');
    const isEweSource = data.source_lang === 'ewe';
    
    const bubble = document.createElement('div');
    bubble.className = `message-bubble source-${data.source_lang}`;
    
    bubble.innerHTML = `
        <div class="message-content">
            <div class="source-line">${data.transcription}</div>
            <div class="target-line">${data.translation}</div>
        </div>
        <div class="message-actions">
            <button class="action-btn" onclick="playAudio('${data.source_audio_url}')">
                <span>🔊</span> Source
            </button>
            <button class="action-btn" onclick="playAudio('${data.audio_url}')">
                <span>🔊</span> Translation
            </button>
        </div>
    `;
    
    log.appendChild(bubble);
    log.scrollTop = log.scrollHeight;
}

function playAudio(url) {
    if (!url || url === 'None') return;
    const audio = new Audio(url);
    audio.play();
}
