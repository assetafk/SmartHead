import argparse
import os
from typing import Dict, Any, List

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import build_datasets_from_root
from .model import ViolenceClassifier
from .transforms import get_val_transform
from .utils import load_model_safetensors, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate violence classifier on validation split")
    parser.add_argument("--data_root", type=str, required=True, help="Root directory of the dataset")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .safetensors checkpoint")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_frames", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backbone", type=str, default="resnet18", choices=["resnet18", "resnet34"])
    parser.add_argument("--results_dir", type=str, default="results")
    return parser.parse_args()


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    all_labels: List[int] = []
    all_preds: List[int] = []

    pbar = tqdm(loader, desc="Eval val", leave=False)
    for frames, labels in pbar:
        frames = frames.to(device)
        labels = labels.to(device)
        logits = model(frames)
        preds = torch.argmax(logits, dim=1)

        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)

    acc = accuracy_score(y_true, y_pred) * 100.0
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred).tolist()

    return {
        "accuracy": acc,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": cm,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.results_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # we only care about val dataset
    _, val_ds = build_datasets_from_root(
        data_root=args.data_root,
        val_size=0.2,
        random_state=args.seed,
        num_frames=args.num_frames,
        train_transform=get_val_transform(),  # not used
        val_transform=get_val_transform(),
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
        pretrained=False,
        freeze_backbone=False,
        num_classes=2,
    ).to(device)
    model = load_model_safetensors(model, args.checkpoint, map_location=str(device))

    metrics = evaluate(model, val_loader, device)
    print(
        f"Val accuracy: {metrics['accuracy']:.2f}%, "
        f"precision: {metrics['precision']:.3f}, recall: {metrics['recall']:.3f}, f1: {metrics['f1']:.3f}"
    )

    out_path = os.path.join(args.results_dir, "val_metrics.json")
    save_json(metrics, out_path)
    print(f"Saved metrics to {out_path}")


if __name__ == "__main__":
    main()

