
from pathlib import Path
import csv
import copy
import random

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms, models
from torchvision.models import EfficientNet_B0_Weights
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]

FACE_DIR = ROOT / "data" / "processed" / "video" / "faces"
MODEL_DIR = ROOT / "models" / "video"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "efficientnet_b0_best.pth"

BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.0001
PATIENCE = 3
IMAGE_SIZE = 224

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


class FaceDataset(Dataset):

    def __init__(self, manifest_path, training=False):

        with open(manifest_path, "r", encoding="utf-8") as file:
            self.records = list(csv.DictReader(file))

        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5)
            if training else transforms.Lambda(lambda x: x),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15
            ) if training else transforms.Lambda(lambda x: x),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        image = Image.open(record["face_path"]).convert("RGB")
        image = self.transform(image)

        # Real = 0, Fake = 1
        label = int(record["label"])

        return image, label


def evaluate(model, loader, criterion, device):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, 100 * correct / total


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    train_manifest = FACE_DIR / "train_manifest.csv"
    val_manifest = FACE_DIR / "val_manifest.csv"

    if not train_manifest.exists() or not val_manifest.exists():
        raise FileNotFoundError("Training or validation manifest missing.")

    train_dataset = FaceDataset(train_manifest, training=True)
    val_dataset = FaceDataset(val_manifest, training=False)

    print("Training face images:", len(train_dataset))
    print("Validation face images:", len(val_dataset))

    # Check class distribution.
    fake_count = sum(
        int(row["label"]) == 1 for row in train_dataset.records
    )
    real_count = len(train_dataset) - fake_count

    print("Training REAL:", real_count)
    print("Training FAKE:", fake_count)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    print("\nLoading pretrained EfficientNet-B0...")

    weights = EfficientNet_B0_Weights.DEFAULT
    model = models.efficientnet_b0(weights=weights)

    input_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(input_features, 2)

    model = model.to(device)

    # Compensate for any remaining class imbalance.
    class_counts = torch.tensor(
        [real_count, fake_count],
        dtype=torch.float
    )

    class_weights = class_counts.sum() / (
        2 * class_counts.clamp(min=1)
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=1
    )

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0
        correct = 0
        total = 0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{EPOCHS}"
        )

        for images, labels in progress:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        train_loss = running_loss / total
        train_accuracy = 100 * correct / total

        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        scheduler.step(val_loss)

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Accuracy: {train_accuracy:.2f}%")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy:.2f}%")

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

            torch.save({
                "model_state_dict": best_state,
                "class_mapping": {
                    "real": 0,
                    "fake": 1
                },
                "image_size": IMAGE_SIZE,
                "architecture": "EfficientNet-B0"
            }, MODEL_PATH)

            print("Best model saved:", MODEL_PATH)

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    print("\n========== TRAINING COMPLETE ==========")
    print("Best validation loss:", best_val_loss)
    print("Model saved at:", MODEL_PATH)


if __name__ == "__main__":
    main()
