# Violence Detection on Real-Life Violence Situations Dataset

This project implements a PyTorch model for **binary video classification** (violence / non-violence) on the
[`Real Life Violence Situations`](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset)
dataset. The final model is saved in **`.safetensors`** format and evaluated on:

- a held-out validation split of the dataset;
- 3–5 real-world videos from the internet.

> Note: The repository should not contain the Kaggle dataset itself. Please download it separately and place it under `data/`.

## Project structure

- `data/` – directory for the Kaggle dataset (not tracked by git).
- `models/` – trained models in `.safetensors` format.
- `results/` – evaluation artifacts (metrics, confusion matrices, predictions on real videos).
- `src/`
  - `dataset.py` – PyTorch `Dataset` for reading videos and sampling frames.
  - `transforms.py` – image transformations and augmentations.
  - `model.py` – model definition (pretrained backbone + temporal pooling + classifier).
  - `train.py` – training and validation loop.
  - `evaluate_kaggle_val.py` – evaluation on validation split of Kaggle dataset.
  - `evaluate_real_videos.py` – evaluation on real-world videos from the internet.
  - `utils.py` – helpers (splits, saving/loading `.safetensors`, metrics utilities, etc.).
- `requirements.txt` – Python dependencies.

## Dataset

1. Download the dataset from Kaggle:
   - `Real Life Violence Situations` by mohamedmustafa.
2. Unpack it under `data/`, for example:
   - `data/Real Life Violence Situations/Violence/*.mp4`
   - `data/Real Life Violence Situations/NonViolence/*.mp4`

If your directory names differ, you can adapt the paths via command-line arguments.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

Tested with:

- Python 3.10+
- PyTorch 2.1+

## Training

Example command (from the project root):

```bash
python -m src.train \
  --data_root "data/Real Life Violence Situations" \
  --output_dir "models" \
  --backbone "resnet18" \
  --epochs 15 \
  --batch_size 4 \
  --num_frames 8
```

Key arguments:

- `--data_root` – root directory of the Kaggle dataset.
- `--output_dir` – where to save models and logs.
- `--backbone` – backbone name (`resnet18`, `resnet34`, etc.).
- `--epochs` – number of training epochs.
- `--batch_size` – number of videos per batch.
- `--num_frames` – number of frames sampled per video.

The best model (by validation accuracy) is saved as:

- `models/violence_classifier_best.safetensors`

along with a simple `training_config.json` describing the hyperparameters.

## Evaluation on validation split

After training, you can re-run evaluation on the validation split:

```bash
python -m src.evaluate_kaggle_val \
  --data_root "data/Real Life Violence Situations" \
  --checkpoint "models/violence_classifier_best.safetensors"
```

This will compute accuracy, precision, recall, F1-score and confusion matrix, and save them under `results/`.

### Example validation results

For one of the training runs on the Kaggle dataset, the model achieved:

- **Accuracy**: 93.75%
- **Precision (violence class)**: 0.94
- **Recall (violence class)**: 0.94
- **F1-score (violence class)**: 0.94

These values are stored in `results/val_metrics.json`.

## Evaluation on real-world videos

Prepare a directory with 3–5 real videos (e.g. `.mp4`, `.avi`) you want to test:

```bash
python -m src.evaluate_real_videos \
  --videos_dir "data/real_videos" \
  --checkpoint "models/violence_classifier_best.safetensors"
```

The script will:

- run the model on each video using the same preprocessing as during validation;
- output predicted class (violence / non-violence) and probabilities;
- save all predictions into `results/real_videos_predictions.json`.

You can then manually inspect these predictions and corresponding videos.

## Notes on model design

- A pretrained 2D backbone (e.g. `resnet18`) from `torchvision` is applied frame-wise.
- For each video, several frames are sampled uniformly, processed independently, then aggregated over time (average pooling).
- The aggregated representation goes through a small classifier head for binary classification.
- We aim for at least **85%+ accuracy** on the validation split while keeping the model relatively lightweight for CPU inference.

