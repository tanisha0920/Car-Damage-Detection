"""Train/evaluate the car damage classifier and report resume metrics."""
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from sklearn.metrics import accuracy_score, classification_report

from model_helper import CarClassifierResNet, class_names

DATA_DIR = Path("data/car_damage")
MODEL_DIR = Path("model")
RESULTS_PATH = Path("metrics.json")
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 5
VAL_SPLIT = 0.2
SEED = 42

VALID_CLASS_DIRS = {
    "F_Breakage": "Front Breakage",
    "F_Crushed": "Front Crushed",
    "F_Normal": "Front Normal",
    "R_Breakage": "Rear Breakage",
    "R_Crushed": "Rear Crushed",
    "R_Normal": "Rear Normal",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def download_dataset():
    if DATA_DIR.exists() and any(DATA_DIR.iterdir()):
        return count_images()

    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="SaiVaibhavS/comprehensive-car-damage",
        repo_type="dataset",
        local_dir=str(DATA_DIR),
    )
    return count_images()


def count_images():
    return sum(
        1
        for folder in VALID_CLASS_DIRS
        for image_path in (DATA_DIR / folder).glob("*")
        if image_path.suffix.lower() in IMAGE_EXTENSIONS
    )


class CarDamageDataset(torch.utils.data.Dataset):
    def __init__(self, root, transform=None):
        self.transform = transform
        self.samples = []
        self.class_names = list(VALID_CLASS_DIRS.values())
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

        for folder, label_name in VALID_CLASS_DIRS.items():
            class_dir = Path(root) / folder
            label_idx = self.class_to_idx[label_name]
            for image_path in class_dir.glob("*"):
                if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                    self.samples.append((str(image_path), label_idx))

    def __getitem__(self, idx):
        from PIL import Image

        path, target = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, target

    def __len__(self):
        return len(self.samples)


class TransformSubset(torch.utils.data.Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform
        self.dataset = subset.dataset

    def __getitem__(self, idx):
        from PIL import Image

        path, target = self.dataset.samples[self.subset.indices[idx]]
        image = Image.open(path).convert("RGB")
        return self.transform(image), target

    def __len__(self):
        return len(self.subset)


def build_loaders():
    train_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    base_ds = CarDamageDataset(DATA_DIR, transform=train_tf)
    val_size = int(len(base_ds) * VAL_SPLIT)
    train_size = len(base_ds) - val_size
    generator = torch.Generator().manual_seed(SEED)
    train_subset, val_subset = random_split(base_ds, [train_size, val_size], generator=generator)
    val_ds = TransformSubset(val_subset, val_tf)

    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    return train_loader, val_loader, len(base_ds), train_size, val_size


def train_and_evaluate():
    device = torch.device("cpu")
    train_loader, val_loader, total_images, train_size, val_size = build_loaders()

    model = CarClassifierResNet(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch {epoch + 1}/{EPOCHS} loss={running_loss / len(train_loader):.4f}")

    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            outputs = model(images.to(device))
            _, predicted = torch.max(outputs, 1)
            preds.extend(predicted.cpu().tolist())
            targets.extend(labels.tolist())

    val_accuracy = accuracy_score(targets, preds) * 100
    report = classification_report(
        targets, preds, target_names=class_names, output_dict=True, zero_division=0
    )

    MODEL_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODEL_DIR / "saved_model.pth")

    sample_batch = next(iter(val_loader))[0][:1]
    with torch.no_grad():
        start = time.perf_counter()
        for _ in range(50):
            model(sample_batch.to(device))
        avg_inference_ms = ((time.perf_counter() - start) / 50) * 1000

    return {
        "total_images": total_images,
        "train_images": train_size,
        "validation_images": val_size,
        "num_classes": len(class_names),
        "validation_accuracy_percent": round(val_accuracy, 1),
        "avg_inference_ms_cpu": round(avg_inference_ms, 1),
        "per_class_f1": {name: round(report[name]["f1-score"] * 100, 1) for name in class_names},
    }


def main():
    image_count = download_dataset()
    print(f"Dataset images found: {image_count}")
    metrics = train_and_evaluate()
    metrics["dataset_images_downloaded"] = image_count
    RESULTS_PATH.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
