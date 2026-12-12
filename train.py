import os
import shutil
import hashlib
from pathlib import Path
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from transformers import AutoImageProcessor, AutoModelForImageClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
import kagglehub

SEED = 42
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "oral_dataset"
MODEL_SAVE_DIR = BASE_DIR / "model"


def md5(file_path):
    return hashlib.md5(file_path.read_bytes()).hexdigest()


def prepare_dataset():
    root_path = Path(kagglehub.dataset_download("zaidpy/oral-cancer-dataset"))
    print("Dataset downloaded to:", root_path)

    sources = {
        "v1": root_path / "Oral Cancer" / "Oral Cancer Dataset",
        "v2": root_path / "Oral cancer Dataset 2.0" / "OC Dataset kaggle new",
    }
    class_folders = {"CANCER": "CANCER", "NON_CANCER": "NON CANCER"}

    for s, p in sources.items():
        assert p.exists(), f"{s} folder not found: {p}"

    records = []
    for src, src_path in sources.items():
        for cls, folder in class_folders.items():
            for p in sorted((src_path / folder).glob("*")):
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    records.append((p, cls, src, md5(p)))

    print("Raw images:", len(records))
    print("Per source/class:", dict(Counter((r[2], r[1]) for r in records)))

    labels_by_hash = {}
    for _, cls, _, h in records:
        labels_by_hash.setdefault(h, set()).add(cls)
    conflict_hashes = {h for h, c in labels_by_hash.items() if len(c) > 1}
    print("Label conflicts:", len(conflict_hashes))

    files, labels, srcs, seen = [], [], [], set()
    dropped = Counter()
    for p, cls, src, h in records:
        if h in conflict_hashes:
            dropped["conflict"] += 1
            continue
        if h in seen:
            dropped[f"duplicate_from_{src}"] += 1
            continue
        seen.add(h)
        files.append(p)
        labels.append(cls)
        srcs.append(src)

    print("Dropped:", dict(dropped))
    print("Unique images:", len(files), {c: labels.count(c) for c in class_folders})

    tr_f, tmp_f, tr_l, tmp_l, tr_s, tmp_s = train_test_split(
        files, labels, srcs, test_size=0.30, stratify=labels, random_state=SEED
    )
    va_f, te_f, va_l, te_l, va_s, te_s = train_test_split(
        tmp_f, tmp_l, tmp_s, test_size=0.50, stratify=tmp_l, random_state=SEED
    )

    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)

    for split, fs, ls, ss in [
        ("train", tr_f, tr_l, tr_s),
        ("val", va_f, va_l, va_s),
        ("test", te_f, te_l, te_s),
    ]:
        for f, l, s in zip(fs, ls, ss):
            out = DATASET_DIR / split / l
            out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, out / f"{s}_{f.name}")


def main():
    prepare_dataset()

    train_path = DATASET_DIR / "train"
    val_path = DATASET_DIR / "val"
    test_path = DATASET_DIR / "test"

    model_name = "microsoft/swin-tiny-patch4-window7-224"
    processor = AutoImageProcessor.from_pretrained(model_name)

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(processor.image_mean, processor.image_std),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(processor.image_mean, processor.image_std),
    ])

    train_data = datasets.ImageFolder(train_path, transform=train_transform)
    val_data = datasets.ImageFolder(val_path, transform=eval_transform)
    test_data = datasets.ImageFolder(test_path, transform=eval_transform)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    batch_size = 8
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    class_names = train_data.classes
    label2id = {label: idx for idx, label in enumerate(class_names)}
    id2label = {idx: label for idx, label in enumerate(class_names)}

    model = AutoModelForImageClassification.from_pretrained(
        model_name,
        num_labels=len(class_names),
        label2id=label2id,
        id2label=id2label,
        ignore_mismatched_sizes=True,
    ).to(device)
    model.config.label2id = label2id
    model.config.id2label = id2label

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.00002)
    epochs = 5

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct_predictions = 0
        total_images = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(pixel_values=images)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_images += images.size(0)
            predictions = outputs.logits.argmax(dim=1)
            correct_predictions += (predictions == labels).sum().item()

        avg_loss = total_loss / len(train_loader)
        train_acc = 100 * correct_predictions / total_images
        print(f"Epoch {epoch+1}/{epochs} | Train Acc: {train_acc:.2f}% | Loss: {avg_loss:.4f}")

    model.eval()
    val_correct = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(pixel_values=images)
            predictions = outputs.logits.argmax(dim=1)
            val_correct += (predictions == labels).sum().item()

    print(f"Validation Accuracy: {(val_correct / len(val_data)) * 100:.2f}%")

    all_labels = []
    all_predictions = []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(pixel_values=images)
            predictions = outputs.logits.argmax(dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    test_accuracy = accuracy_score(all_labels, all_predictions)
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(all_labels, all_predictions, target_names=class_names))
    print("Precision:", precision_score(all_labels, all_predictions, pos_label=0))
    print("Recall:", recall_score(all_labels, all_predictions, pos_label=0))
    print("F1-score:", f1_score(all_labels, all_predictions, pos_label=0))

    cm = confusion_matrix(all_labels, all_predictions)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "confusion_matrix.png")
    plt.close()

    report_dict = classification_report(
        all_labels, all_predictions, target_names=class_names, output_dict=True
    )
    df_report = pd.DataFrame(report_dict).iloc[:-1, : len(class_names)].T
    plt.figure(figsize=(10, 5))
    sns.heatmap(df_report, annot=True, cmap="Blues", fmt=".2f", cbar=True, annot_kws={"size": 12})
    plt.title("Classification Metrics Report")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "classification_report.png")
    plt.close()

    model.save_pretrained(MODEL_SAVE_DIR)
    processor.save_pretrained(MODEL_SAVE_DIR)
    print(f"Model saved successfully to {MODEL_SAVE_DIR}")


if __name__ == "__main__":
    main()