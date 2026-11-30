import os
import librosa
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import DataLoader, Dataset, random_split

EMOTIONS = [
    "anger",
    "disgust",
    "fear",
    "happiness",
    "pleasant_surprise",
    "sadness",
    "neutral",
]


def extract_mel_spectrogram(audio_path: str, max_length: int = 128) -> torch.Tensor:
    """Load an audio file and convert it into a 3-channel Mel-Spectrogram tensor."""
    y, sr = librosa.load(audio_path, sr=16000)
    mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    mel_spectrogram_db = librosa.power_to_db(mel_spectrogram, ref=np.max)

    pad_width = max_length - mel_spectrogram_db.shape[1]
    if pad_width > 0:
        mel_spectrogram_db = np.pad(
            mel_spectrogram_db, pad_width=((0, 0), (0, pad_width)), mode="constant"
        )
    else:
        mel_spectrogram_db = mel_spectrogram_db[:, :max_length]

    mel_spectrogram_3ch = np.repeat(mel_spectrogram_db[np.newaxis, :, :], 3, axis=0)
    return torch.tensor(mel_spectrogram_3ch, dtype=torch.float32)


class EmotionDataset(Dataset):
    """Dataset for loading TESS emotional speech audio files as Mel-Spectrograms."""

    def __init__(self, data_path: str, emotions: list[str] = EMOTIONS):
        self.data_path = data_path
        self.emotions = emotions
        self.file_list: list[str] = []
        self.labels: list[int] = []

        for idx, emotion in enumerate(emotions):
            emotion_folders = [f"YAF_{emotion}", f"OAF_{emotion}"]
            for folder in emotion_folders:
                folder_path = os.path.join(data_path, folder)
                if os.path.exists(folder_path):
                    for file_name in os.listdir(folder_path):
                        self.file_list.append(os.path.join(folder_path, file_name))
                        self.labels.append(idx)

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, idx: int):
        tensor = extract_mel_spectrogram(self.file_list[idx])
        return tensor, torch.tensor(self.labels[idx], dtype=torch.long)


class EmotionRecognitionModel(nn.Module):
    """VGG16-based transfer learning model for Speech Emotion Recognition."""

    def __init__(self, num_classes: int = len(EMOTIONS)):
        super().__init__()
        self.vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        for param in self.vgg.parameters():
            param.requires_grad = False
        self.vgg.classifier[6] = nn.Linear(
            self.vgg.classifier[6].in_features, num_classes
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.vgg(x)


def train_emotion_model(
    data_path: str,
    num_epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-4,
    model_save_path: str = "emotion_recognition_model.pth",
):
    """Train and evaluate the VGG16 emotion recognition model on TESS."""
    dataset = EmotionDataset(data_path, EMOTIONS)
    if len(dataset) == 0:
        raise FileNotFoundError(
            f"No audio files found in '{data_path}'. "
            "Ensure the TESS dataset is extracted there."
        )

    train_size = int(0.7 * len(dataset))
    val_size = int(0.15 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    model = EmotionRecognitionModel(num_classes=len(EMOTIONS))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_samples = 0

        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_correct += (outputs.argmax(dim=1) == labels).sum().item()
            train_samples += labels.size(0)

        avg_train_loss = train_loss / len(train_loader)
        train_acc = train_correct / train_samples
        print(
            f"Epoch [{epoch + 1}/{num_epochs}], "
            f"Training Loss: {avg_train_loss:.4f}, Training Accuracy: {train_acc:.4f}"
        )

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_samples = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                val_correct += (outputs.argmax(dim=1) == labels).sum().item()
                val_samples += labels.size(0)

        avg_val_loss = val_loss / len(val_loader)
        val_acc = val_correct / val_samples
        print(
            f"Epoch [{epoch + 1}/{num_epochs}], "
            f"Validation Loss: {avg_val_loss:.4f}, Validation Accuracy: {val_acc:.4f}"
        )

    torch.save(model.state_dict(), model_save_path)
    print(f"Saved trained model to {model_save_path}")

    model.eval()
    test_loss = 0.0
    test_correct = 0
    test_samples = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            test_correct += (outputs.argmax(dim=1) == labels).sum().item()
            test_samples += labels.size(0)

    print(
        f"Test Loss: {test_loss / len(test_loader):.4f}, "
        f"Test Accuracy: {test_correct / test_samples:.4f}"
    )


def predict_emotion(
    audio_path: str, model_path: str = "emotion_recognition_model.pth"
) -> str:
    """Predict the emotion of an audio file using a trained EmotionRecognitionModel."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model '{model_path}' not found. "
            "Run `python emotion_recognition.py --train <TESS_DATA_PATH>` first."
        )

    model = EmotionRecognitionModel(num_classes=len(EMOTIONS))
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()

    input_tensor = extract_mel_spectrogram(audio_path).unsqueeze(0)
    with torch.no_grad():
        output = model(input_tensor)
        predicted_class = output.argmax(dim=1).item()
    return EMOTIONS[predicted_class]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Speech Emotion Recognition (VGG16)")
    parser.add_argument(
        "--train",
        type=str,
        help="Path to TESS dataset directory to train the emotion model",
    )
    parser.add_argument(
        "--predict",
        type=str,
        help="Path to an audio file to predict its emotion",
    )
    parser.add_argument(
        "--epochs", type=int, default=10, help="Number of training epochs"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="emotion_recognition_model.pth",
        help="Path to save/load the trained model",
    )
    args = parser.parse_args()

    if args.train:
        train_emotion_model(
            args.train, num_epochs=args.epochs, model_save_path=args.model_path
        )
    elif args.predict:
        print("Predicted Emotion:", predict_emotion(args.predict, args.model_path))
    else:
        parser.print_help()
