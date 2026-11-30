# Whisper ASR with Speech Emotion Recognition

A Python pipeline that combines **OpenAI Whisper** (`openai/whisper-small`) for automatic speech recognition (ASR) with a custom **PyTorch** model for speech emotion recognition (SER).

## Features

- **Speech-to-Text:** Transcribes English audio using `openai/whisper-small` with automatic 16 kHz resampling.
- **Emotion Recognition:** Predicts speaker emotion using a trained PyTorch model (`emotion_recognition_model.pth`).
- **Audio Support:** Handles `.wav` and `.flac` audio inputs via `soundfile` and `torchaudio`.

## Project Structure

- `asr_whisper.py` — Main entry point for loading Whisper, resampling audio, generating transcriptions, and running emotion prediction.
- `emotion_recognition.py` — Emotion classification model definition, training routine, and inference helper (`predict_emotion`).
- `emotion_recognition_model.pth` — Pre-trained PyTorch weights for emotion classification.

## Setup & Usage

1. Install dependencies:
   ```bash
   pip install torch torchaudio transformers soundfile requests
   ```

2. Run transcription and emotion recognition:
   ```bash
   python asr_whisper.py
   ```

3. *(Optional)* Train or retrain the emotion recognition model on the TESS dataset:
   ```bash
   python emotion_recognition.py --train <TESS_DATA_PATH>
   ```
