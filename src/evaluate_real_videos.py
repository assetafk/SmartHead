import argparse
import os
from typing import List, Dict, Any

import cv2
import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

from .model import ViolenceClassifier
from .transforms import get_val_transform
from .utils import load_model_safetensors, save_json, set_seed
from .dataset import _get_video_length_frames, _read_frame_at, _sample_frame_indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained model on real-world videos")
    parser.add_argument("--videos_dir", type=str, required=True, help="Directory with real-world videos")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .safetensors checkpoint")
    parser.add_argument("--num_frames", type=int, default=8)
    parser.add_argument("--backbone", type=str, default="resnet18", choices=["resnet18", "resnet34"])
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def list_video_files(root: str, exts=(".mp4", ".avi", ".mov", ".mkv")) -> List[str]:
    paths: List[str] = []
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            if fname.lower().endswith(exts):
                paths.append(os.path.join(dirpath, fname))
    return paths


@torch.no_grad()
def run_inference_on_videos(
    model: torch.nn.Module,
    video_paths: List[str],
    num_frames: int,
    device: torch.device,
) -> List[Dict[str, Any]]:
    transform = get_val_transform()
    results: List[Dict[str, Any]] = []

    for path in tqdm(video_paths, desc="Real videos"):
        total_frames = _get_video_length_frames(path)
        frame_indices = _sample_frame_indices(total_frames, num_frames)

        frames_tensors = []
        for fi in frame_indices:
            frame = _read_frame_at(path, fi)
            if frame is None:
                frame = _read_frame_at(path, 0)
                if frame is None:
                    frame = np.zeros((224, 224, 3), dtype=np.uint8)
            frame_img = Image.fromarray(frame)
            frame_t = transform(frame_img)
            frames_tensors.append(frame_t)

        video_tensor = torch.stack(frames_tensors, dim=0).unsqueeze(0).to(device)  # (1, T, C, H, W)
        logits = model(video_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0].tolist()
        pred_class = int(np.argmax(probs))

        results.append(
            {
                "path": path,
                "predicted_class": pred_class,
                "prob_non_violence": float(probs[0]),
                "prob_violence": float(probs[1]),
            }
        )

    return results


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.results_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    video_paths = list_video_files(args.videos_dir)
    if not video_paths:
        raise RuntimeError(f"No video files found in {args.videos_dir}")

    model = ViolenceClassifier(
        backbone_name=args.backbone,
        pretrained=False,
        freeze_backbone=False,
        num_classes=2,
    ).to(device)
    model = load_model_safetensors(model, args.checkpoint, map_location=str(device))
    model.eval()

    results = run_inference_on_videos(model, video_paths, num_frames=args.num_frames, device=device)
    out_path = os.path.join(args.results_dir, "real_videos_predictions.json")
    save_json(results, out_path)
    print(f"Saved predictions for {len(results)} videos to {out_path}")


if __name__ == "__main__":
    main()

