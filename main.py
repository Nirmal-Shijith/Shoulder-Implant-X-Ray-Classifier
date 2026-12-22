import os
from collections import Counter

import albumentations as A
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, WeightedRandomSampler, random_split

from model import DEFAULT_EXCLUDED_CLASS, MODEL_PATH, ShoulderImplantDataset, get_model

DATASET_PATH = os.environ.get("DATASET_PATH", os.path.join("temp shoulder", "shoulder_implants"))
MIN_IMAGES_PER_CLASS = 10
MAX_IMAGES_PER_CLASS = 15
IMAGE_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 120
EARLY_STOPPING_PATIENCE = 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4


def build_train_transform(image_size: int) -> A.Compose:
    return A.Compose([
        A.RandomResizedCrop(height=image_size, width=image_size, scale=(0.8, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.Rotate(limit=30, p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=20, p=0.5),
        A.OneOf([
            A.MotionBlur(blur_limit=1),
            A.MedianBlur(blur_limit=1),
            A.GaussianBlur(blur_limit=1),
        ], p=0.2),
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0)),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5)),
        ], p=0.2),
        A.RandomBrightnessContrast(p=0.5),
        A.CLAHE(clip_limit=2, p=0.2),
        A.CoarseDropout(max_holes=8, max_height=image_size // 10, max_width=image_size // 10, p=0.5),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    correct, total, total_loss = 0, 0, 0.0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total, total_loss / len(loader)


def plot_confusion_matrix(labels, preds, class_names):
    conf_mat = confusion_matrix(labels, preds, labels=list(range(len(class_names))))
    plt.figure(figsize=(12, 10))
    sns.heatmap(conf_mat, annot=False, xticklabels=class_names, yticklabels=class_names, cmap="Blues", fmt="d")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()


def main():
    if not os.path.isdir(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_PATH}. "
            "Set the DATASET_PATH environment variable to your dataset location."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset = ShoulderImplantDataset(
        DATASET_PATH,
        transform=build_train_transform(IMAGE_SIZE),
        min_images_per_class=MIN_IMAGES_PER_CLASS,
        max_images_per_class=MAX_IMAGES_PER_CLASS,
        excluded_class=DEFAULT_EXCLUDED_CLASS,
    )
    num_classes = len(dataset.classes)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_labels = [dataset.labels[i] for i in train_dataset.indices]
    class_counts = Counter(train_labels)
    sample_weights = [1.0 / class_counts[label] for label in train_labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = get_model(num_classes=num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=5, factor=0.5)

    best_acc = 0.0
    epochs_without_improve = 0

    for epoch in range(EPOCHS):
        model.train()
        correct, total, running_loss = 0, 0, 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total
        train_loss = running_loss / len(train_loader)
        val_acc, val_loss = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_acc)

        print(
            f"[{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            epochs_without_improve = 0
            torch.save(model.state_dict(), MODEL_PATH)
            print("Saved best model")
        else:
            epochs_without_improve += 1
            print(f"No improvement for {epochs_without_improve} epoch(s)")
            if epochs_without_improve >= EARLY_STOPPING_PATIENCE:
                print("Early stopping triggered")
                break

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            _, preds = torch.max(model(images), 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print("\nFinal Classification Report:\n")
    print(
        classification_report(
            all_labels,
            all_preds,
            labels=list(range(num_classes)),
            target_names=dataset.classes,
            zero_division=0,
        )
    )
    plot_confusion_matrix(all_labels, all_preds, dataset.classes)


if __name__ == "__main__":
    main()
