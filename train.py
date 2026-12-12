"""Train a from-scratch CNN on local RAISE TIFFs vs Synthbuster fake images.

The AI folder is scanned recursively. Every file under it is one AI class.
This script does not download data. Pass the two folders on the command line.

Example (Windows):
    python train.py --real "RAISE TIFF를 받은 폴더" --ai "C:\\Users\\dongj\\synthbuster\\orig\\fake"
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model import (
    CHECKPOINT_PATH,
    RealAiNet,
    load_checkpoint,
    non_blocking_for,
    pick_device,
    pin_memory_for,
    new_run_checkpoint_path,
    save_best_weights,
)
from preprocess import (
    FEATHER_MAX,
    FEATHER_MIN,
    blend_real_border,
    cover_with_patch,
    draw_patch,
    drop_unreadable,
    high_frequency_residual,
    list_images,
    load_input,
)

SEED = 42
MAX_EPOCHS = 15
BATCH_SIZE = 8
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOP_PATIENCE = 3
# Label 1 is AI. Sigmoid(logit) is P(AI). A probability of 0.5 or higher is "AI 생성".
AI_LABEL = 1.0
REAL_LABEL = 0.0


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _split_one_class(paths: list[Path], rng: random.Random) -> tuple[list[Path], list[Path], list[Path]]:
    ordered = list(paths)
    rng.shuffle(ordered)
    total = len(ordered)
    n_train = (total * 80) // 100
    n_val = (total * 10) // 100
    n_test = total - n_train - n_val
    # Two RAISE photos have to share a split so a mix never crosses train/val/test.
    if min(n_train, n_val, n_test) < 2:
        raise SystemExit(
            f"After balancing, each class has {total} images. "
            "Need at least 20 per class so train, val, and test each have two or more photos."
        )
    return (
        ordered[:n_train],
        ordered[n_train : n_train + n_val],
        ordered[n_train + n_val :],
    )


def build_splits(
    real_paths: list[Path], ai_paths: list[Path], seed: int = SEED
) -> dict[str, list[Path] | dict[str, list[Path]]]:
    """Drop unreadable files, subsample the larger class, then split source files 80/10/10.

    Each source photo is placed in one split before any mix is built.
    Each skipped path is printed once here, before any epoch starts.
    """
    rng = random.Random(seed)
    real_paths = drop_unreadable(sorted(real_paths, key=lambda path: str(path).lower()))
    ai_paths = drop_unreadable(sorted(ai_paths, key=lambda path: str(path).lower()))
    rng.shuffle(real_paths)
    rng.shuffle(ai_paths)
    count = min(len(real_paths), len(ai_paths))
    if count == 0:
        raise SystemExit("Both folders need at least one image.")
    real_kept = real_paths[:count]
    ai_kept = ai_paths[:count]
    real_train, real_val, real_test = _split_one_class(real_kept, rng)
    ai_train, ai_val, ai_test = _split_one_class(ai_kept, rng)
    grouped = {
        "train": {"real": real_train, "ai": ai_train},
        "val": {"real": real_val, "ai": ai_val},
        "test": {"real": real_test, "ai": ai_test},
    }
    seen: dict[str, str] = {}
    for split_name, classes in grouped.items():
        for paths in classes.values():
            for path in paths:
                key = str(path)
                if key in seen:
                    raise SystemExit(f"{path} is in both {seen[key]} and {split_name}.")
                seen[key] = split_name
    return {
        "train": grouped["train"],
        "val": grouped["val"],
        "test": grouped["test"],
        "real_readable": real_paths,
        "ai_readable": ai_paths,
    }


def mix_rng(split: str, index: int, epoch: int) -> random.Random:
    """Train redraws with the epoch. Val and test stay on seed 42."""
    if split == "train":
        return random.Random(f"{SEED}:train:{epoch}:{index}")
    return random.Random(f"{SEED}:{split}:{index}")


def partner_indexes(count: int, center: int) -> list[int]:
    """One or two other photos in the same split. Never the center photo."""
    extra = 2 if count >= 3 and center % 2 == 1 else 1
    extra = min(extra, count - 1)
    indexes: list[int] = []
    step = 1
    while len(indexes) < extra:
        candidate = (center + step) % count
        if candidate != center:
            indexes.append(candidate)
        step += 1
        if step > count:
            break
    return indexes


def _rgb_from_cache(path: Path) -> torch.Tensor:
    """RGB of a cached model input. Does not reopen the file when the cache exists."""
    return load_input(path)[:3].contiguous()


class MixedSamples(Dataset):
    """On-the-fly mixes. Nothing is written to an image folder."""

    def __init__(self, real_paths: list[Path], ai_paths: list[Path], split: str) -> None:
        if len(real_paths) < 2:
            raise SystemExit(f"{split} needs at least two RAISE images to blend.")
        if len(ai_paths) < 1:
            raise SystemExit(f"{split} needs at least one AI image.")
        self.real_paths = list(real_paths)
        self.ai_paths = list(ai_paths)
        self.split = split
        self.epoch = 0
        self.samples = [("real", index) for index in range(len(self.real_paths))]
        self.samples += [("ai", index) for index in range(len(self.ai_paths))]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        kind, source_index = self.samples[index]
        rng = mix_rng(self.split, index, self.epoch)
        feather = rng.randint(FEATHER_MIN, FEATHER_MAX)
        real_index = source_index if kind == "real" else source_index % len(self.real_paths)
        partners = partner_indexes(len(self.real_paths), real_index)
        center = _rgb_from_cache(self.real_paths[real_index])
        others = [_rgb_from_cache(self.real_paths[partner]) for partner in partners]
        mixed = blend_real_border(center, others, feather)
        if kind == "ai":
            source = _rgb_from_cache(self.ai_paths[source_index])
            top, left, side = draw_patch(rng, mixed.shape[-1], feather)
            mixed = cover_with_patch(mixed, source, top, left, side, feather)
            label = AI_LABEL
        else:
            label = REAL_LABEL
        return high_frequency_residual(mixed), torch.tensor(label, dtype=torch.float32)


def make_loader(
    real_paths: list[Path],
    ai_paths: list[Path],
    split: str,
    shuffle: bool,
    generator: torch.Generator | None,
    pin_memory: bool,
) -> DataLoader:
    return DataLoader(
        MixedSamples(real_paths, ai_paths, split),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        generator=generator if shuffle else None,
        pin_memory=pin_memory,
    )


def accumulate_metrics(logits: torch.Tensor, labels: torch.Tensor, counts: dict[str, int]) -> None:
    # Sigmoid only here. The loss sees raw logits.
    predicted_ai = torch.sigmoid(logits) >= 0.5
    actual_ai = labels >= 0.5
    counts["total"] += int(labels.numel())
    counts["correct"] += int((predicted_ai == actual_ai).sum().item())
    counts["ai_total"] += int(actual_ai.sum().item())
    counts["real_total"] += int((~actual_ai).sum().item())
    counts["ai_as_real"] += int((actual_ai & ~predicted_ai).sum().item())
    counts["real_as_ai"] += int((~actual_ai & predicted_ai).sum().item())


def rates(counts: dict[str, int]) -> dict[str, float | int]:
    total = counts["total"]
    ai_total = counts["ai_total"]
    real_total = counts["real_total"]
    return {
        "accuracy": counts["correct"] / total if total else float("nan"),
        "false_real_rate": counts["ai_as_real"] / ai_total if ai_total else float("nan"),
        "false_ai_rate": counts["real_as_ai"] / real_total if real_total else float("nan"),
        "ai_as_real": counts["ai_as_real"],
        "ai_total": ai_total,
        "real_as_ai": counts["real_as_ai"],
        "real_total": real_total,
    }


def format_metrics(metrics: dict[str, float | int]) -> str:
    return (
        f"accuracy {metrics['accuracy']:.4f}  "
        f"false_real_rate {metrics['false_real_rate']:.4f} "
        f"({metrics['ai_as_real']}/{metrics['ai_total']})  "
        f"false_ai_rate {metrics['false_ai_rate']:.4f} "
        f"({metrics['real_as_ai']}/{metrics['real_total']})"
    )


def train_one_epoch(
    model: RealAiNet,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
) -> float:
    model.train()
    loader.dataset.set_epoch(epoch)
    total_loss = 0.0
    total_count = 0
    non_blocking = non_blocking_for(device)
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=non_blocking)
        labels = labels.to(device, non_blocking=non_blocking)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        batch = int(labels.shape[0])
        total_loss += loss.item() * batch
        total_count += batch
    return total_loss / total_count


@torch.no_grad()
def evaluate(
    model: RealAiNet, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> tuple[float, dict[str, float | int]]:
    model.eval()
    total_loss = 0.0
    total_count = 0
    counts = {
        "total": 0,
        "correct": 0,
        "ai_total": 0,
        "real_total": 0,
        "ai_as_real": 0,
        "real_as_ai": 0,
    }
    non_blocking = non_blocking_for(device)
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=non_blocking)
        labels = labels.to(device, non_blocking=non_blocking)
        logits = model(inputs)
        loss = criterion(logits, labels)
        batch = int(labels.shape[0])
        total_loss += loss.item() * batch
        total_count += batch
        accumulate_metrics(logits, labels, counts)
    return total_loss / total_count, rates(counts)


def run_training(real_dir: Path | str, ai_dir: Path | str) -> None:
    """Train on the two folders and save checkpoints/best.pt.

    train.py and train.ipynb both call this, so the split, mixes, optimizer, and early stop match.
    """
    set_seed(SEED)
    ai_dir_path = Path(ai_dir)
    listed_real = list_images(Path(real_dir))
    # One AI label for every image under this tree, including dalle3, firefly, and stable-diffusion-xl.
    listed_ai = list_images(ai_dir_path)
    splits = build_splits(listed_real, listed_ai, SEED)
    real_paths = splits["real_readable"]
    ai_paths = splits["ai_readable"]
    n_real = len(real_paths)
    n_ai = len(ai_paths)
    ai_subfolders = sorted(
        {
            path.relative_to(ai_dir_path).parts[0]
            for path in ai_paths
            if len(path.relative_to(ai_dir_path).parts) > 1
        }
    )
    per_class = min(n_real, n_ai)

    device = pick_device()
    print(f"device: {device}", flush=True)
    print(f"real images: {n_real}", flush=True)
    print(f"ai images: {n_ai}", flush=True)
    if ai_subfolders:
        print(f"ai subfolders, one class: {', '.join(ai_subfolders)}", flush=True)
    if n_real != n_ai:
        larger = "real" if n_real > n_ai else "ai"
        print(f"subsampled {larger} from {max(n_real, n_ai)} down to {per_class}", flush=True)
    print(f"balanced per class: {per_class}", flush=True)
    for name in ("train", "val", "test"):
        group = splits[name]
        print(f"{name}: {len(group['real'])} real, {len(group['ai'])} ai", flush=True)
    print(
        f"mix: RAISE border feather {FEATHER_MIN}-{FEATHER_MAX} px; "
        "train redraws patch position and size each epoch; val/test fixed at seed 42",
        flush=True,
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)
    pin_memory = pin_memory_for(device)
    train_loader = make_loader(
        splits["train"]["real"],
        splits["train"]["ai"],
        "train",
        shuffle=True,
        generator=generator,
        pin_memory=pin_memory,
    )
    val_loader = make_loader(
        splits["val"]["real"],
        splits["val"]["ai"],
        "val",
        shuffle=False,
        generator=None,
        pin_memory=pin_memory,
    )
    test_loader = make_loader(
        splits["test"]["real"],
        splits["test"]["ai"],
        "test",
        shuffle=False,
        generator=None,
        pin_memory=pin_memory,
    )

    model = RealAiNet().to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"parameters: {parameter_count}", flush=True)
    # Logits in, no sigmoid inside the loss.
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_loss = float("inf")
    stale_epochs = 0
    best_epoch = 0
    run_path: Path | None = None
    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        val_loss, val_metrics = evaluate(model, val_loader, criterion, device)
        print(
            f"epoch {epoch}/{MAX_EPOCHS}  train_loss {train_loss:.4f}  "
            f"val_loss {val_loss:.4f}  {format_metrics(val_metrics)}",
            flush=True,
        )
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            stale_epochs = 0
            if run_path is None:
                run_path = new_run_checkpoint_path()
            save_best_weights(model, run_path, CHECKPOINT_PATH)
        else:
            stale_epochs += 1
            if stale_epochs >= EARLY_STOP_PATIENCE:
                print(
                    f"early stop at epoch {epoch} (best val_loss {best_loss:.4f} at epoch {best_epoch})",
                    flush=True,
                )
                break

    if best_epoch == 0:
        raise SystemExit("No checkpoint was saved because validation loss was never finite.")
    print(f"best val_loss {best_loss:.4f} at epoch {best_epoch}", flush=True)
    model = load_checkpoint(CHECKPOINT_PATH, device)
    test_loss, test_metrics = evaluate(model, test_loader, criterion, device)
    print(f"test_loss {test_loss:.4f}  {format_metrics(test_metrics)}", flush=True)
    print(f"saved {run_path}", flush=True)
    print(f"saved {CHECKPOINT_PATH}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a small CNN to separate RAISE photos from AI images in a folder tree."
    )
    parser.add_argument("--real", required=True, type=Path, help="Folder of RAISE TIFF real photos")
    parser.add_argument(
        "--ai",
        required=True,
        type=Path,
        help="AI image folder, scanned recursively as one class",
    )
    args = parser.parse_args()
    run_training(args.real, args.ai)


if __name__ == "__main__":
    main()
