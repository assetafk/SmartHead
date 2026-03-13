import argparse
import json
import os
from typing import Dict, Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from .dataset import build_datasets_from_root
from .model import ViolenceClassifier
from .transforms import get_train_transform, get_val_transform
from .utils import save_model_safetensors, save_training_config, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train violence classifier on Real Life Violence Situations dataset")
    parser.add_argument("--data_root", type=str, required=True, help="Root directory of the dataset")
    parser.add_argument("--output_dir", type=str, default="models", help="Directory to save models and configs")
    parser.add_argument("--backbone", type=str, default="resnet18", choices=["resnet18", "resnet34"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_frames", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze_backbone", action="store_true")
    return parser.parse_args()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Train", leave=False)
    for frames, labels in pbar:
        frames = frames.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(frames)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * frames.size(0)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix(loss=loss.item())

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct * 100.0 / max(total, 1)
    return {"loss": epoch_loss, "accuracy": epoch_acc}


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Val", leave=False)
    for frames, labels in pbar:
        frames = frames.to(device)
        labels = labels.to(device)

        logits = model(frames)
        loss = criterion(logits, labels)

        running_loss += loss.item() * frames.size(0)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct * 100.0 / max(total, 1)
    return {"loss": epoch_loss, "accuracy": epoch_acc}


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_transform = get_train_transform()
    val_transform = get_val_transform()

    train_ds, val_ds = build_datasets_from_root(
        data_root=args.data_root,
        val_size=0.2,
        random_state=args.seed,
        num_frames=args.num_frames,
        train_transform=train_transform,
        val_transform=val_transform,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = ViolenceClassifier(
        backbone_name=args.backbone,
        pretrained=True,
        freeze_backbone=args.freeze_backbone,
        num_classes=2,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_acc = 0.0
    best_ckpt_path = os.path.join(args.output_dir, "violence_classifier_best.safetensors")
    history: Dict[str, Any] = {"train": [], "val": []}

    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate(model, val_loader, criterion, device)

        print(
            f"Train loss: {train_metrics['loss']:.4f}, acc: {train_metrics['accuracy']:.2f}% | "
            f"Val loss: {val_metrics['loss']:.4f}, acc: {val_metrics['accuracy']:.2f}%"
        )

        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

        scheduler.step(val_metrics["accuracy"])

        if val_metrics["accuracy"] > best_acc:
            best_acc = val_metrics["accuracy"]
            save_model_safetensors(model, best_ckpt_path)
            print(f"Saved new best model with val acc {best_acc:.2f}% to {best_ckpt_path}")

    # save training history and config
    history_path = os.path.join(args.output_dir, "training_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    config = vars(args)
    config["best_val_accuracy"] = best_acc
    config_path = os.path.join(args.output_dir, "training_config.json")
    save_training_config(config, config_path)
    print(f"Best val accuracy: {best_acc:.2f}%. Config saved to {config_path}")


if __name__ == "__main__":
    main()

