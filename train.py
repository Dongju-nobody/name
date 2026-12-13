"""Train a from-scratch CNN on local RAISE TIFFs vs Synthbuster fake images.

The AI folder is scanned recursively. Every file under it is one AI class.
This script does not download data. Pass the two folders on the command line.

Example (Windows):
    python train.py --real "RAISE TIFF를 받은 폴더" --ai "C:\\Users\\dongj\\synthbuster\\orig\\fake"
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model import (
    CHECKPOINT_PATH,
    REGION_SIZE,
    REGION_STRIDE,
    RealAiNet,
    assert_cell_repeat_alignment,
    assert_finite_region_loss,
    backward_window_samples,
    image_logits,
    load_checkpoint,
    non_blocking_for,
    pick_device,
    pin_memory_for,
    new_run_checkpoint_path,
    region_origins,
    save_best_weights,
    window_logits,
    window_targets,
)
from preprocess import (
    FEATHER_MAX,
    FEATHER_MIN,
    IMAGE_SIZE,
    blend_pixel_mask,
    blend_real_border,
    border_feather_alpha,
    cover_with_patch,
    draw_patch,
    drop_unreadable,
    high_frequency_residual,
    list_images,
    load_input,
    mixed_pixel_mask,
    patch_pixel_mask,
)

SEED = 42
MAX_EPOCHS = 20
BATCH_SIZE = 4
LEARNING_RATE = 0.0003
WEIGHT_DECAY = 1e-4
EARLY_STOP_PATIENCE = 3
# Label 1 is AI. Sigmoid(logit) is P(AI). A probability of 0.5 or higher is "AI 생성".
AI_LABEL = 1.0
REAL_LABEL = 0.0


def _window_positions(size: int) -> list[tuple[int, int]]:
    origins = region_origins(size)
    return [(y, x) for y in origins for x in origins]


def boundary_window_flags(pixel_mask: torch.Tensor) -> torch.Tensor:
    """1 when the window contains a mixed pixel. 0 when every pixel in it is 0."""
    flags = []
    for y, x in _window_positions(int(pixel_mask.shape[-1])):
        crop = pixel_mask[y : y + REGION_SIZE, x : x + REGION_SIZE]
        flags.append(AI_LABEL if bool((crop >= 0.5).any()) else REAL_LABEL)
    return torch.tensor(flags, dtype=torch.float32)


def _class_indices(labels: torch.Tensor) -> tuple[list[int], list[int]]:
    flat = labels.detach().reshape(-1).cpu()
    positive = (flat >= 0.5).nonzero(as_tuple=False).view(-1).tolist()
    negative = (flat < 0.5).nonzero(as_tuple=False).view(-1).tolist()
    return positive, negative


def _cap_both_classes(
    positive: list[int], negative: list[int], rng: random.Random
) -> tuple[list[int], list[int]]:
    """Offer min(count1, count0) windows of each class from one image."""
    keep = min(len(positive), len(negative))
    if len(positive) > keep:
        positive = rng.sample(positive, keep)
    if len(negative) > keep:
        negative = rng.sample(negative, keep)
    return positive, negative


def _sample_covering(
    offers: list[tuple[int, int]],
    target: int,
    must_cover: list[int],
    rng: random.Random,
) -> list[tuple[int, int]]:
    """Sample `target` windows. Each image in `must_cover` keeps one when it fits."""
    if target == 0:
        return []
    if target > len(offers):
        raise RuntimeError(f"Cannot sample {target} windows from {len(offers)}.")
    if target == len(offers):
        return list(offers)
    by_image: dict[int, list[int]] = {}
    for image, window in offers:
        by_image.setdefault(image, []).append(window)
    selected: list[tuple[int, int]] = []
    cover = [image for image in must_cover if by_image.get(image)]
    if len(cover) > target:
        cover = rng.sample(cover, target)
    for image in cover:
        selected.append((image, rng.choice(by_image[image])))
    need = target - len(selected)
    if need:
        taken = set(selected)
        pool = [item for item in offers if item not in taken]
        if need > len(pool):
            raise RuntimeError(f"Cannot sample {need} windows from {len(pool)}.")
        selected.extend(rng.sample(pool, need))
    return selected


def build_epoch_loss_masks(rows: list[torch.Tensor], rng: random.Random) -> list[torch.Tensor]:
    """Pick an equal number of boundary and real windows for this epoch.

    A boundary window contains a mixed pixel. A real window does not. An image
    with both kinds offers min(count1, count0) of each. An image with only one
    kind still offers its windows, so an untouched real is not dropped. The
    larger pool is sampled down to the smaller pool. While that sample has
    room, every all-real image keeps at least one real window.
    """
    offer1: list[tuple[int, int]] = []
    offer0: list[tuple[int, int]] = []
    only0: list[int] = []
    only1: list[int] = []
    for image, labels in enumerate(rows):
        positive, negative = _class_indices(labels)
        if positive and negative:
            positive, negative = _cap_both_classes(positive, negative, rng)
            offer1.extend((image, window) for window in positive)
            offer0.extend((image, window) for window in negative)
        elif negative:
            only0.append(image)
            offer0.extend((image, window) for window in negative)
        elif positive:
            only1.append(image)
            offer1.extend((image, window) for window in positive)
    target = min(len(offer1), len(offer0))
    if len(offer1) > target:
        chosen1 = _sample_covering(offer1, target, only1, rng)
        chosen0 = list(offer0)
    elif len(offer0) > target:
        chosen1 = list(offer1)
        chosen0 = _sample_covering(offer0, target, only0, rng)
    else:
        chosen1 = list(offer1)
        chosen0 = list(offer0)
    if len(chosen1) != len(chosen0):
        raise RuntimeError("Epoch loss did not keep an equal window count.")
    picked: list[list[int]] = [[] for _ in rows]
    for image, window in [*chosen1, *chosen0]:
        picked[image].append(window)
    masks: list[torch.Tensor] = []
    for image, labels in enumerate(rows):
        mask = torch.zeros(int(labels.reshape(-1).numel()), dtype=torch.bool)
        if picked[image]:
            mask[picked[image]] = True
        masks.append(mask)
    if target >= len(only0):
        for image in only0:
            if not bool(masks[image].any()):
                raise RuntimeError("An untouched real contributed no label-0 windows.")
    if target >= len(only1):
        for image in only1:
            if not bool(masks[image].any()):
                raise RuntimeError("A label-1-only image contributed no windows.")
    return masks


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def quarter_count(count: int) -> int:
    """Nearest integer of count/4. A half rounds up."""
    return (count + 2) // 4


def _split_one_class(
    paths: list[Path], rng: random.Random, minimum: int, kind: str
) -> tuple[list[Path], list[Path], list[Path]]:
    ordered = list(paths)
    rng.shuffle(ordered)
    total = len(ordered)
    n_train = (total * 80) // 100
    n_val = (total * 10) // 100
    n_test = total - n_train - n_val
    if min(n_train, n_val, n_test) < minimum:
        raise SystemExit(
            f"After the 80/10/10 split, a {kind} split has {min(n_train, n_val, n_test)} images. "
            f"Need at least {minimum} {kind} images in each of train, val, and test."
        )
    return (
        ordered[:n_train],
        ordered[n_train : n_train + n_val],
        ordered[n_train + n_val :],
    )


def allocate_roles(real_paths: list[Path]) -> dict[str, list[Path] | int]:
    """Reserve one quarter of this split's RAISE photos. The rest are untouched false samples.

    True samples match the false count: half are blends of two reserved photos, half are
    one reserved photo plus a Synthbuster patch.
    """
    reserved_count = quarter_count(len(real_paths))
    reserved_paths = list(real_paths[:reserved_count])
    false_paths = list(real_paths[reserved_count:])
    if len(reserved_paths) < 2 or not false_paths:
        raise SystemExit(
            f"This split has {len(real_paths)} RAISE images. "
            "Need enough to reserve two mix ingredients and keep an untouched false photo."
        )
    false_keys = {str(path) for path in false_paths}
    if any(str(path) in false_keys for path in reserved_paths):
        raise SystemExit("A false photo was also reserved as a mix ingredient.")
    true_count = len(false_paths)
    return {
        "false": false_paths,
        "reserved": reserved_paths,
        "n_blend": true_count // 2,
        "n_patch": true_count - true_count // 2,
    }


def build_splits(
    real_paths: list[Path], ai_paths: list[Path], seed: int = SEED
) -> dict[str, list[Path] | dict[str, list[Path] | int]]:
    """Drop unreadable files, split source files 80/10/10, then allocate labels inside each split.

    Each source photo is placed in one split before any mix is built.
    Each skipped path is printed once here, before any epoch starts.
    """
    rng = random.Random(seed)
    real_paths = drop_unreadable(sorted(real_paths, key=lambda path: str(path).lower()))
    ai_paths = drop_unreadable(sorted(ai_paths, key=lambda path: str(path).lower()))
    if not real_paths or not ai_paths:
        raise SystemExit("Both folders need at least one readable image.")
    rng.shuffle(real_paths)
    rng.shuffle(ai_paths)
    # Six RAISE photos can reserve two ingredients and still leave a false sample.
    real_train, real_val, real_test = _split_one_class(real_paths, rng, minimum=6, kind="RAISE")
    ai_train, ai_val, ai_test = _split_one_class(ai_paths, rng, minimum=1, kind="AI")
    raw = {
        "train": (real_train, ai_train),
        "val": (real_val, ai_val),
        "test": (real_test, ai_test),
    }
    grouped: dict[str, dict[str, list[Path] | int]] = {}
    seen: dict[str, str] = {}
    for split_name, (split_real, split_ai) in raw.items():
        roles = allocate_roles(split_real)
        roles["ai"] = list(split_ai)
        grouped[split_name] = roles
        for path in [*roles["false"], *roles["reserved"], *roles["ai"]]:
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


def _rgb_from_cache(path: Path) -> torch.Tensor:
    """RGB of a cached model input. Does not reopen the file when the cache exists."""
    return load_input(path)[:3].contiguous()


class MixedSamples(Dataset):
    """False samples are untouched reals. True mixes are built on load and not saved."""

    def __init__(
        self,
        false_paths: list[Path],
        reserved_paths: list[Path],
        ai_paths: list[Path],
        n_blend: int,
        n_patch: int,
        split: str,
    ) -> None:
        if len(reserved_paths) < 2:
            raise SystemExit(f"{split} needs at least two reserved RAISE images.")
        if n_patch > 0 and not ai_paths:
            raise SystemExit(f"{split} needs an AI image for the Synthbuster patch.")
        self.false_paths = list(false_paths)
        self.reserved_paths = list(reserved_paths)
        self.ai_paths = list(ai_paths)
        self.split = split
        self.epoch = 0
        self.samples = [("false", index) for index in range(len(self.false_paths))]
        self.samples += [("blend", index) for index in range(n_blend)]
        self.samples += [("patch", index) for index in range(n_patch)]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.samples)

    def _sample_draw(self, index: int) -> tuple[str, int, int, tuple[int, int, int] | None]:
        """Kind, source index, feather, and patch rectangle. False samples have no mix."""
        kind, source_index = self.samples[index]
        if kind == "false":
            return kind, source_index, 0, None
        rng = mix_rng(self.split, index, self.epoch)
        feather = rng.randint(FEATHER_MIN, FEATHER_MAX)
        if kind == "blend":
            return kind, source_index, feather, None
        return kind, source_index, feather, draw_patch(rng, IMAGE_SIZE, feather)

    def pixel_mask_for(self, index: int) -> torch.Tensor:
        """Pixel labels for this epoch's draw. Does not open an image file.

        1 only where the compositing alpha mixes two photos. Pure patch interior
        and untouched photos are 0.
        """
        kind, _source_index, feather, patch = self._sample_draw(index)
        if kind == "false":
            return torch.zeros(IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
        if kind == "blend":
            return blend_pixel_mask(IMAGE_SIZE, feather)
        if patch is None:
            raise RuntimeError("A patch sample needs a patch rectangle.")
        top, left, side = patch
        return patch_pixel_mask(IMAGE_SIZE, top, left, side, feather)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        kind, source_index, feather, patch = self._sample_draw(index)
        pixel_mask = self.pixel_mask_for(index)
        if kind == "false":
            # Untouched cached tensor. This photo is not an ingredient in a true mix.
            tensor = load_input(self.false_paths[source_index])
            return tensor, torch.tensor(REAL_LABEL), pixel_mask, index
        if kind == "blend":
            center_index = source_index % len(self.reserved_paths)
            other_index = (center_index + 1) % len(self.reserved_paths)
            center = _rgb_from_cache(self.reserved_paths[center_index])
            other = _rgb_from_cache(self.reserved_paths[other_index])
            mixed = blend_real_border(center, [other], feather)
        else:
            if patch is None:
                raise RuntimeError("A patch sample needs a patch rectangle.")
            base = _rgb_from_cache(self.reserved_paths[source_index % len(self.reserved_paths)])
            source = _rgb_from_cache(self.ai_paths[source_index % len(self.ai_paths)])
            top, left, side = patch
            mixed = cover_with_patch(base, source, top, left, side, feather)
        return high_frequency_residual(mixed), torch.tensor(AI_LABEL), pixel_mask, index


def make_loader(
    group: dict[str, list[Path] | int],
    split: str,
    shuffle: bool,
    generator: torch.Generator | None,
    pin_memory: bool,
) -> DataLoader:
    return DataLoader(
        MixedSamples(
            group["false"],
            group["reserved"],
            group["ai"],
            int(group["n_blend"]),
            int(group["n_patch"]),
            split,
        ),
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
    dataset = loader.dataset
    dataset.set_epoch(epoch)
    # One draw for the epoch. Boundary windows are those that contain a mixed pixel.
    rows = [dataset.pixel_mask_for(index) for index in range(len(dataset))]
    flags = [boundary_window_flags(mask) for mask in rows]
    masks = build_epoch_loss_masks(flags, random.Random(f"{SEED}:loss-windows:{epoch}"))
    total_loss = 0.0
    total_count = 0
    non_blocking = non_blocking_for(device)
    for inputs, _image_labels, pixel_labels, indices in loader:
        for local, index in enumerate(indices.tolist()):
            if not torch.equal(pixel_labels[local].cpu(), rows[int(index)]):
                raise RuntimeError("Pixel labels changed after the epoch draw.")
        window_mask = torch.stack([masks[int(index)] for index in indices.tolist()])
        count = int(window_mask.sum().item())
        if count == 0:
            continue
        inputs = inputs.to(device, non_blocking=non_blocking)
        pixel_labels = pixel_labels.to(device, non_blocking=non_blocking)
        optimizer.zero_grad(set_to_none=True)
        # Selected windows only. Loss is the mean over their pixels.
        # On DirectML their backward runs on CPU.
        loss_value = backward_window_samples(model, inputs, pixel_labels, criterion, window_mask)
        optimizer.step()
        total_loss += loss_value * count
        total_count += count
    if total_count == 0:
        raise RuntimeError("Training loss had no windows.")
    return total_loss / total_count


@torch.no_grad()
def evaluate(
    model: RealAiNet, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> tuple[float, dict[str, float | int]]:
    """Score every pixel of every window. Loss and rates count pixels, not the photo.

    A pixel is 1 only where two photos are mixed. Pure patch interior and
    untouched real are 0. Early stopping reads this mean pixel loss.
    Prediction of a later unseen photo stays the max pixel logit.
    """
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
    for inputs, _image_labels, pixel_labels, _indices in loader:
        inputs = inputs.to(device, non_blocking=non_blocking)
        pixel_labels = pixel_labels.to(device, non_blocking=non_blocking)
        logits = window_logits(model, inputs)
        targets = window_targets(pixel_labels)
        if tuple(logits.shape) != tuple(targets.shape):
            raise RuntimeError(
                f"Pixel logits {tuple(logits.shape)} do not match labels {tuple(targets.shape)}."
            )
        flat_logits = logits.reshape(-1)
        flat_labels = targets.reshape(-1)
        count = int(flat_labels.numel())
        if count == 0:
            continue
        loss = criterion(flat_logits, flat_labels)
        total_loss += loss.item() * count
        total_count += count
        accumulate_metrics(flat_logits, flat_labels, counts)
    if total_count == 0:
        raise RuntimeError("Validation loss had no pixels.")
    return total_loss / total_count, rates(counts)


def check_cpu_blend_pixel_loss() -> None:
    """One 768 blend on CPU: mixed pixels are 1, a pixel outside the feather is 0, loss is finite.

    The check also locks the 64x64 map to the window, a pure patch interior at 0,
    and an equal count of boundary versus real windows. It does not touch the training RNG.
    """
    with torch.random.fork_rng():
        torch.manual_seed(0)
        feather = 15
        generator = torch.Generator().manual_seed(0)
        center = torch.rand(3, IMAGE_SIZE, IMAGE_SIZE, generator=generator)
        other = torch.rand(3, IMAGE_SIZE, IMAGE_SIZE, generator=generator)
        blended = blend_real_border(center, [other], feather)
        alpha = border_feather_alpha(IMAGE_SIZE, feather)
        mask = blend_pixel_mask(IMAGE_SIZE, feather)
        mixed = (alpha > 0) & (alpha < 1)
        if mask.shape != (IMAGE_SIZE, IMAGE_SIZE) or not torch.equal(mask.bool(), mixed):
            raise SystemExit("Blend mask is not 1 only where two photos are mixed.")
        outside = IMAGE_SIZE // 2
        if float(mask[outside, outside]) != 0.0 or float(mask[feather, outside]) != 0.0:
            raise SystemExit("A pixel outside the feather is not 0.")
        band = feather // 2
        if float(mask[band, outside]) != 1.0 or float(mask[0, outside]) != 0.0:
            raise SystemExit("A mixed pixel is not 1, or the unmixed edge is not 0.")
        if not torch.allclose(blended[:, outside, outside], center[:, outside, outside]):
            raise SystemExit("The blend center does not match the center photo.")
        if not torch.allclose(blended[:, 0, outside], other[:, 0, outside]):
            raise SystemExit("The blend edge does not match the other photo.")
        expected_mix = center[:, band, outside] * alpha[band, outside] + other[:, band, outside] * (
            1.0 - alpha[band, outside]
        )
        if not torch.allclose(blended[:, band, outside], expected_mix):
            raise SystemExit("A mixed pixel is not the compositing blend.")
        if not torch.equal(mask, mixed_pixel_mask(alpha)):
            raise SystemExit("Blend labels do not use the compositing alpha.")

        top, left, side = 200, 180, 160
        base = torch.rand(3, IMAGE_SIZE, IMAGE_SIZE, generator=generator)
        source = torch.rand(3, IMAGE_SIZE, IMAGE_SIZE, generator=generator)
        covered = cover_with_patch(base, source, top, left, side, feather)
        patch_mask = patch_pixel_mask(IMAGE_SIZE, top, left, side, feather)
        interior_y, interior_x = top + side // 2, left + side // 2
        if float(patch_mask[interior_y, interior_x]) != 0.0:
            raise SystemExit("Pure patch interior is not 0.")
        if float(patch_mask[top + band, left + side // 2]) != 1.0:
            raise SystemExit("A mixed patch pixel is not 1.")
        if float(patch_mask[0, 0]) != 0.0:
            raise SystemExit("A pixel outside the patch is not 0.")
        if not torch.allclose(covered[:, interior_y, interior_x], source[:, interior_y, interior_x]):
            raise SystemExit("Pure patch interior is not the source photo.")

        assert_cell_repeat_alignment()
        flags = boundary_window_flags(mask)
        positions = _window_positions(IMAGE_SIZE)
        corner = positions.index((0, 0))
        center_window = positions.index((384, 384))
        if float(flags[corner]) != 1.0 or float(flags[center_window]) != 0.0:
            raise SystemExit("Boundary windows are not the ones that contain mixed pixels.")
        if int((flags >= 0.5).sum()) != 44 or int((flags < 0.5).sum()) != 100:
            raise SystemExit(
                "Expected 44 boundary and 100 real windows on the 768 blend, got "
                f"{int((flags >= 0.5).sum())} and {int((flags < 0.5).sum())}."
            )
        real_flags = boundary_window_flags(torch.zeros(IMAGE_SIZE, IMAGE_SIZE))
        epoch_masks = build_epoch_loss_masks([flags, real_flags], random.Random(0))
        n_boundary = 0
        n_real = 0
        for chosen, row_flags in zip(epoch_masks, (flags, real_flags), strict=True):
            picked = chosen.nonzero(as_tuple=False).view(-1)
            values = row_flags[picked]
            n_boundary += int((values >= 0.5).sum())
            n_real += int((values < 0.5).sum())
        if n_boundary != n_real or n_boundary == 0 or not bool(epoch_masks[1].any()):
            raise SystemExit(
                f"Epoch sampler picked {n_boundary} boundary and {n_real} real windows."
            )
        gathered = window_targets(mask.unsqueeze(0))
        sample_origin = (128, 192)
        sample_index = positions.index(sample_origin)
        y2, x2 = sample_origin
        if not torch.equal(gathered[0, sample_index], mask[y2 : y2 + REGION_SIZE, x2 : x2 + REGION_SIZE]):
            raise SystemExit("A window's pixel labels are not mask[y:y+64, x:x+64].")

        model = RealAiNet().cpu()
        wide: list[tuple[int, ...]] = []

        def _watch(_module, _inputs, output):
            if isinstance(output, torch.Tensor) and output.ndim > 4:
                wide.append(tuple(output.shape))

        handles = [module.register_forward_hook(_watch) for module in model.modules()]
        try:
            model.eval()
            image = high_frequency_residual(blended).unsqueeze(0)
            y, x = 0, 0
            with torch.no_grad():
                logits = model(image[:, :, y : y + REGION_SIZE, x : x + REGION_SIZE])
            if tuple(logits.shape) != (1, REGION_SIZE, REGION_SIZE):
                raise SystemExit(f"Window forward returned {tuple(logits.shape)}, not (1, 64, 64).")
            target = mask[y : y + REGION_SIZE, x : x + REGION_SIZE]
            if float(target[63, 63]) != float(mask[y + 63, x + 63]) or float(target[63, 63]) != 0.0:
                raise SystemExit("logit[63, 63] is not the window pixel outside the feather.")
            if float(target[band, 32]) != 1.0:
                raise SystemExit("A mixed pixel inside the corner window is not 1.")
            loss = nn.functional.binary_cross_entropy_with_logits(logits.reshape(-1), target.reshape(-1))
            if not torch.isfinite(logits).all() or not math.isfinite(float(loss)):
                raise SystemExit("Pixel BCE on the 768 blend was not finite.")
            score = image_logits(model, image)
            if tuple(score.shape) != (1,) or not math.isfinite(float(score)):
                raise SystemExit("The image score is not one finite max pixel logit.")
            model.train()
            window_mask = torch.zeros(1, flags.numel(), dtype=torch.bool)
            window_mask[0, corner] = True
            window_mask[0, center_window] = True
            trained = backward_window_samples(
                model, image, mask.unsqueeze(0), nn.BCEWithLogitsLoss(), window_mask
            )
        finally:
            for handle in handles:
                handle.remove()
        grads_ok = all(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )
        if not math.isfinite(trained) or not grads_ok:
            raise SystemExit("CPU backward of the blend windows was not finite.")
        if wide:
            raise SystemExit(f"A module returned a tensor above 4D: {wide[0]}")
        print(
            f"blend pixel check: feather {feather} mixed {int(mixed.sum())} "
            f"outside_feather 0 loss {float(loss):.4f} "
            f"map logit[i, j] = mask[y+i, x+j]",
            flush=True,
        )


def run_training(real_dir: Path | str, ai_dir: Path | str) -> None:
    """Train on the two folders and save checkpoints/best.pt.

    train.py and train.ipynb both call this, so the split, mixes, optimizer, and early stop match.
    """
    set_seed(SEED)
    check_cpu_blend_pixel_loss()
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
    device = pick_device()
    print(f"device: {device}", flush=True)
    print(f"real images: {n_real}", flush=True)
    print(f"ai images: {n_ai}", flush=True)
    if ai_subfolders:
        print(f"ai subfolders, one class: {', '.join(ai_subfolders)}", flush=True)
    for name in ("train", "val", "test"):
        group = splits[name]
        print(
            f"{name}: false {len(group['false'])}, true blend {group['n_blend']}, "
            f"true patch {group['n_patch']}, reserved {len(group['reserved'])}",
            flush=True,
        )
    print(
        f"mix: 1/4 of each split's RAISE photos are ingredients; false samples are untouched; "
        f"true count matches false, half blends and half patches; feather {FEATHER_MIN}-{FEATHER_MAX} px; "
        "train redraws patch position and size each epoch; val/test fixed at seed 42",
        flush=True,
    )
    print(
        f"region: {REGION_SIZE} stride {REGION_STRIDE}; "
        "each window returns a 64x64 logit map aligned to the blend mask; "
        "a pixel is 1 only where two photos mix; "
        "train loss is mean BCE over pixels in an equal count of boundary and real windows; "
        "boundary windows contain a mixed pixel; "
        "val/test score every pixel (accuracy, false_real_rate, false_ai_rate, val_loss); "
        "early stop follows that pixel val_loss; "
        "predict of a later unseen photo is the max pixel logit",
        flush=True,
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)
    pin_memory = pin_memory_for(device)
    train_loader = make_loader(splits["train"], "train", shuffle=True, generator=generator, pin_memory=pin_memory)
    val_loader = make_loader(splits["val"], "val", shuffle=False, generator=None, pin_memory=pin_memory)
    test_loader = make_loader(splits["test"], "test", shuffle=False, generator=None, pin_memory=pin_memory)

    model = RealAiNet().to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"parameters: {parameter_count}", flush=True)
    assert_finite_region_loss(model)
    # Logits in, no sigmoid inside the loss.
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_loss = float("inf")
    stale_epochs = 0
    best_epoch = 0
    run_path: Path | None = None
    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        # Pixel mean BCE. Early stopping follows this, not an image max logit.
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
