import os
from typing import List, Tuple, Callable, Optional

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .utils import VideoSample, collect_video_paths, train_val_split


def _get_video_length_frames(path: str) -> int:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return 0
    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return length


def _read_frame_at(path: str, frame_idx: int) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    success, frame = cap.read()
    cap.release()
    if not success:
        return None
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame


def _sample_frame_indices(num_frames: int, num_samples: int) -> List[int]:
    if num_frames <= 0:
        return [0] * num_samples
    if num_frames <= num_samples:
        return list(range(num_frames)) + [num_frames - 1] * (num_samples - num_frames)
    step = num_frames / float(num_samples)
    return [int(step * i) for i in range(num_samples)]


class VideoDataset(Dataset):
    def __init__(
        self,
        samples: List[VideoSample],
        transform: Callable,
        num_frames: int = 8,
    ) -> None:
        self.samples = samples
        self.transform = transform
        self.num_frames = num_frames

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        sample = self.samples[idx]
        num_total_frames = _get_video_length_frames(sample.path)
        frame_indices = _sample_frame_indices(num_total_frames, self.num_frames)

        frames: List[torch.Tensor] = []
        for fi in frame_indices:
            frame = _read_frame_at(sample.path, fi)
            if frame is None:
                # if reading failed, try first frame as fallback
                frame = _read_frame_at(sample.path, 0)
                if frame is None:
                    # create a dummy black frame
                    frame = np.zeros((224, 224, 3), dtype=np.uint8)
            # convert numpy array (H, W, C) to PIL Image expected by torchvision transforms
            frame_img = Image.fromarray(frame)
            frame_t = self.transform(frame_img)
            frames.append(frame_t)

        frames_tensor = torch.stack(frames, dim=0)  # (T, C, H, W)
        label = int(sample.label)
        return frames_tensor, label


def build_datasets_from_root(
    data_root: str,
    val_size: float = 0.2,
    random_state: int = 42,
    num_frames: int = 8,
    train_transform: Callable = None,
    val_transform: Callable = None,
) -> Tuple[Dataset, Dataset]:
    class_to_label = {"Violence": 1, "NonViolence": 0}
    samples = collect_video_paths(data_root, class_to_label)
    if len(samples) == 0:
        raise RuntimeError(f"No video files found in {data_root}. Check dataset path and structure.")

    train_samples, val_samples = train_val_split(samples, val_size=val_size, random_state=random_state)

    if train_transform is None or val_transform is None:
        raise ValueError("train_transform and val_transform must be provided.")

    train_ds = VideoDataset(train_samples, transform=train_transform, num_frames=num_frames)
    val_ds = VideoDataset(val_samples, transform=val_transform, num_frames=num_frames)
    return train_ds, val_ds

