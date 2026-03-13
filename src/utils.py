import json
import os
from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict, Any

import numpy as np
from safetensors.torch import save_file, load_file
import torch
from sklearn.model_selection import train_test_split


@dataclass
class VideoSample:
    path: str
    label: int


def collect_video_paths(
    root_dir: str,
    class_to_label: Dict[str, int],
    exts: Tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv"),
) -> List[VideoSample]:
    samples: List[VideoSample] = []
    for class_name, label in class_to_label.items():
        class_dir = os.path.join(root_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        for dirpath, _, filenames in os.walk(class_dir):
            for fname in filenames:
                if fname.lower().endswith(exts):
                    samples.append(VideoSample(path=os.path.join(dirpath, fname), label=label))
    return samples


def train_val_split(
    samples: List[VideoSample],
    val_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[List[VideoSample], List[VideoSample]]:
    paths = [s.path for s in samples]
    labels = [s.label for s in samples]
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        paths,
        labels,
        test_size=val_size,
        random_state=random_state,
        stratify=labels if len(set(labels)) > 1 else None,
    )

    def _reconstruct(ps: List[str], ys: List[int]) -> List[VideoSample]:
        return [VideoSample(path=p, label=int(y)) for p, y in zip(ps, ys)]

    return _reconstruct(train_paths, train_labels), _reconstruct(val_paths, val_labels)


def save_model_safetensors(model: torch.nn.Module, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state_dict = model.state_dict()
    tensor_dict = {k: v.detach().cpu() for k, v in state_dict.items()}
    save_file(tensor_dict, path)


def load_model_safetensors(model: torch.nn.Module, path: str, map_location: str = "cpu") -> torch.nn.Module:
    tensors = load_file(path, device=map_location)
    model.load_state_dict(tensors, strict=True)
    return model


def save_json(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_training_config(config: Dict[str, Any], path: str) -> None:
    save_json(config, path)


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

