import os
import requests
import soundfile as sf
import torch
import torchaudio
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from emotion_recognition import predict_emotion


def main():
    model_name = "openai/whisper-small"
    print(f"Loading pretrained model: {model_name}...")
    processor = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name)

    url = "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/1.flac"
    audio_path = "test_happy.wav"
    if not os.path.exists(audio_path):
        print(f"Downloading sample audio to {audio_path}...")
        response = requests.get(url)
        response.raise_for_status()
        with open(audio_path, "wb") as f:
            f.write(response.content)

    audio_np, sampling_rate = sf.read(audio_path, dtype="float32")
    audio = torch.from_numpy(audio_np)

    # Whisper expects 16kHz audio
    if sampling_rate != 16000:
        resampler = torchaudio.transforms.Resample(sampling_rate, 16000)
        audio = resampler(audio)

    inputs = processor(
        audio.squeeze().numpy(),
        sampling_rate=16000,
        return_tensors="pt",
    )

    with torch.no_grad():
        predicted_ids = model.generate(
            inputs["input_features"],
            language="en",
            task="transcribe",
        )

    transcription = processor.batch_decode(
        predicted_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    print("Transcription:", transcription)

    emotion_model_path = "emotion_recognition_model.pth"
    if os.path.exists(emotion_model_path):
        emotion = predict_emotion(audio_path, emotion_model_path)
        print("Predicted Emotion:", emotion)
    else:
        print(
            f"Note: '{emotion_model_path}' not found. "
            "Train it with `python emotion_recognition.py --train <TESS_DATA_PATH>` "
            "to enable emotion detection."
        )


if __name__ == "__main__":
    main()
