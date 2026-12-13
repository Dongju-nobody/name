"""Predict one image with the checkpoint from train.py.

Prints only a Korean label: 실사 or AI 생성.
A later unseen photo is the maximum window logit. Validation and test score
every window instead of that maximum.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from model import CHECKPOINT_PATH, image_logits, load_checkpoint, pick_device
from preprocess import load_input


def print_label(label: str) -> None:
    try:
        print(label)
    except UnicodeEncodeError:
        sys.stdout.buffer.write(label.encode("utf-8") + b"\n")
        sys.stdout.buffer.flush()


def predict_label(image_path: Path | str) -> str:
    """Return 실사 or AI 생성. predict.py and the notebook both use this.

    An unreadable file is skipped: its path is printed once and no label is returned.
    The score is the maximum window logit, so one high window makes the photo AI.
    """
    path = Path(image_path).expanduser()
    if not path.is_file():
        raise SystemExit(f"Not an image file: {path}")
    try:
        inputs = load_input(path)
    except Exception:
        print(f"skipped {path}", flush=True)
        raise SystemExit(1) from None
    device = pick_device()
    model = load_checkpoint(CHECKPOINT_PATH, device)
    inputs = inputs.unsqueeze(0).to(device)
    with torch.no_grad():
        logit = image_logits(model, inputs)
        probability_ai = torch.sigmoid(logit).item()
    if probability_ai >= 0.5:
        return "AI 생성"
    return "실사"


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify one image as real or AI.")
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    print_label(predict_label(args.image))


if __name__ == "__main__":
    main()
