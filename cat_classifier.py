"""
고양이 품종 분류 모델 (단일 파일)

사용법:
  python cat_classifier.py train
  python cat_classifier.py predict Sphynx/Sphynx_8.jpg
  python cat_classifier.py predict ./test_images/
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_MODEL_PATH = Path(__file__).parent / "checkpoints" / "best_model.pth"


# ── 유틸 ──────────────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── 모델 ──────────────────────────────────────────────────────────────────────

def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def save_checkpoint(path: Path, model: nn.Module, class_names: list[str], epoch: int, val_acc: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state_dict": model.state_dict(), "class_names": class_names, "epoch": epoch, "val_acc": val_acc},
        path,
    )


def load_checkpoint(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    class_names = checkpoint["class_names"]
    model = build_model(len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, class_names, checkpoint


# ── 데이터셋 ──────────────────────────────────────────────────────────────────

def get_transforms(train: bool):
    if train:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class CatBreedDataset(Dataset):
    def __init__(self, root: Path, transform=None) -> None:
        self.root = Path(root)
        self.transform = transform
        self.samples: list[tuple[str, int]] = []
        self.classes: list[str] = []
        self.class_to_idx: dict[str, int] = {}

        for breed_dir in sorted(self.root.iterdir()):
            if not breed_dir.is_dir() or breed_dir.name.startswith("."):
                continue
            images = [p for p in breed_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            if not images:
                continue
            class_name = breed_dir.name
            class_idx = self.class_to_idx.setdefault(class_name, len(self.classes))
            if class_idx == len(self.classes):
                self.classes.append(class_name)
            for image_path in sorted(images):
                self.samples.append((str(image_path), class_idx))

        if not self.samples:
            raise FileNotFoundError(f"이미지 데이터를 찾을 수 없습니다: {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


class TransformSubset(Dataset):
    def __init__(self, subset, transform) -> None:
        self.subset = subset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, index: int):
        image, label = self.subset[index]
        return self.transform(image), label


def create_dataloaders(data_dir: Path, batch_size: int = 32, val_ratio: float = 0.2, seed: int = 42):
    full_dataset = CatBreedDataset(data_dir, transform=None)
    class_names = full_dataset.classes

    generator = torch.Generator().manual_seed(seed)
    val_size = int(len(full_dataset) * val_ratio)
    train_size = len(full_dataset) - val_size
    train_subset, val_subset = random_split(full_dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(TransformSubset(train_subset, get_transforms(train=True)), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TransformSubset(val_subset, get_transforms(train=False)), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, class_names


# ── 학습 ──────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        correct += outputs.max(1)[1].eq(labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        correct += outputs.max(1)[1].eq(labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total


def run_train(args) -> None:
    device = get_device()
    print(f"Device: {device}")

    train_loader, val_loader, class_names = create_dataloaders(args.data_dir, args.batch_size, args.val_ratio)
    print(f"Classes ({len(class_names)}): {', '.join(class_names)}")
    print(f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)}")

    model = build_model(len(class_names), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = StepLR(optimizer, step_size=5, gamma=0.1)

    best_acc = 0.0
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} | val loss {val_loss:.4f} acc {val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint(args.output, model, class_names, epoch, val_acc)
            print(f"  -> Best model saved (val acc: {val_acc:.4f})")

    print(f"\nTraining done in {(time.time() - start) / 60:.1f} min. Best val accuracy: {best_acc:.4f}")
    print(f"Model saved to: {args.output}")


# ── 추론 ──────────────────────────────────────────────────────────────────────

def collect_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


@torch.no_grad()
def predict_image(model, class_names: list[str], image_path: Path, device: torch.device):
    tensor = get_transforms(train=False)(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
    probabilities = torch.softmax(model(tensor), dim=1)[0]
    top_prob, top_idx = probabilities.max(0)
    top5 = sorted(zip(class_names, probabilities.tolist()), key=lambda x: x[1], reverse=True)[:5]
    return {"image": str(image_path), "predicted_breed": class_names[top_idx.item()], "confidence": top_prob.item(), "top5": top5}


def run_predict(args) -> None:
    if not args.model.exists():
        raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다: {args.model}\n먼저 `python cat_classifier.py train`으로 학습하세요.")

    device = get_device()
    model, class_names, checkpoint = load_checkpoint(args.model, device)
    val_acc = checkpoint.get("val_acc")
    print(f"Loaded model (val acc: {val_acc:.4f})" if val_acc else "Loaded model")
    print(f"Device: {device}\n")

    images = collect_images(args.input)
    if not images:
        raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {args.input}")

    for image_path in images:
        result = predict_image(model, class_names, image_path, device)
        print(f"Image: {result['image']}")
        print(f"  예측: {result['predicted_breed']} ({result['confidence']:.2%})")
        print("  Top 5:")
        for breed, prob in result["top5"]:
            print(f"    - {breed}: {prob:.2%}")
        print()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="고양이 품종 분류")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="모델 학습")
    train_parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent)
    train_parser.add_argument("--epochs", type=int, default=10)
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument("--lr", type=float, default=1e-4)
    train_parser.add_argument("--val-ratio", type=float, default=0.2)
    train_parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)

    predict_parser = subparsers.add_parser("predict", help="이미지 분류")
    predict_parser.add_argument("input", type=Path, help="이미지 파일 또는 폴더")
    predict_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)

    args = parser.parse_args()
    if args.command == "train":
        run_train(args)
    elif args.command == "predict":
        run_predict(args)


if __name__ == "__main__":
    main()
