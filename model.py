"""Small conv/pool network for real vs AI images.

Stride-2 convolutions and max pools shrink the input quickly so a batch of 8
fits in limited GPU memory. The head pools whatever map that backbone emits
down to 4x4, then uses the same Linear 1024 to 128. The module returns logits.
Sigmoid is applied only for metrics and prediction, because the loss is
BCEWithLogitsLoss.
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

CHECKPOINT_PATH = Path(__file__).resolve().parent / "checkpoints" / "best.pt"

# 512 ends at 4x4 and 768 ends at 6x6. The pool below makes both 4x4x64.
FEATURE_CHANNELS = 64
FEATURE_SIZE = 4
# 128 keeps a ~64px patch from being averaged across the whole 768 image.
# Stride 128 steps to the next window. A 768 image is 6 by 6 of these.
REGION_SIZE = 128
REGION_STRIDE = 128
# Each window is forwarded alone and released before the next. Do not stack them.
REGION_CHUNK = 1


class RealAiNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, FEATURE_CHANNELS, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(FEATURE_CHANNELS, FEATURE_CHANNELS, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((FEATURE_SIZE, FEATURE_SIZE)),
            nn.Flatten(),
            nn.Linear(FEATURE_CHANNELS * FEATURE_SIZE * FEATURE_SIZE, 128),
            nn.Dropout(p=0.3),
            nn.Linear(128, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # (N,) logits. Do not run sigmoid here.
        features = self.backbone(inputs)
        # A 128px region ends at 1x1. DirectML adaptive_avg_pool2d returns NaN
        # when asked to upsample that map to 4x4, so repeat it to 4x4 first.
        if features.shape[-2] < FEATURE_SIZE or features.shape[-1] < FEATURE_SIZE:
            features = _match_adaptive_upsample(features)
            return self.head[1:](features).squeeze(1)
        return self.head(features).squeeze(1)


def _repeat_cells(features: torch.Tensor, factor_h: int, factor_w: int) -> torch.Tensor:
    """Repeat each spatial cell. DirectML rejects tensors above 4D."""
    height, width = int(features.shape[-2]), int(features.shape[-1])
    if height == 1 and width == 1:
        return features.repeat(1, 1, factor_h, factor_w)
    columns = [
        features[:, :, :, index : index + 1].repeat(1, 1, 1, factor_w) for index in range(width)
    ]
    widened = torch.cat(columns, dim=3)
    rows = [
        widened[:, :, index : index + 1, :].repeat(1, 1, factor_h, 1) for index in range(height)
    ]
    return torch.cat(rows, dim=2)


def _match_adaptive_upsample(features: torch.Tensor) -> torch.Tensor:
    """Return the 4x4 map AdaptiveAvgPool2d would emit when upsampling.

    Integer multiples are a repeat of each cell. Every tensor stays 4D.
    """
    if features.ndim != 4:
        raise RuntimeError(f"Expected NCHW, got {tuple(features.shape)}")
    height, width = int(features.shape[-2]), int(features.shape[-1])
    if height < 1 or width < 1:
        raise RuntimeError(f"Backbone map is empty: {tuple(features.shape)}")
    if FEATURE_SIZE % height != 0 or FEATURE_SIZE % width != 0:
        pooled = F.adaptive_avg_pool2d(features.cpu(), (FEATURE_SIZE, FEATURE_SIZE))
        return pooled.to(device=features.device, dtype=features.dtype)
    return _repeat_cells(features, FEATURE_SIZE // height, FEATURE_SIZE // width)


def assert_finite_region_loss(model: RealAiNet) -> None:
    """A finite dummy batch must not produce a NaN region-max loss."""
    training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        count = 2 * 4 * 192 * 192
        dummy = torch.linspace(0, 1, count, dtype=torch.float32).reshape(2, 4, 192, 192)
        dummy = dummy.to(device)
        labels = torch.tensor([0.0, 1.0], device=device)
        with torch.no_grad():
            logits = image_logits(model, dummy)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
        if not torch.isfinite(logits).all() or not torch.isfinite(loss):
            raise SystemExit("Region scoring produced a non-finite loss on a finite dummy batch.")
        print(f"region loss check: {float(loss.detach().cpu()):.4f}", flush=True)
    finally:
        model.train(training)


def region_origins(length: int, region: int = REGION_SIZE, stride: int = REGION_STRIDE) -> list[int]:
    """Window starts. The last window is flush with the far edge."""
    if length <= region:
        return [0]
    origins = list(range(0, length - region + 1, stride))
    last = length - region
    if origins[-1] != last:
        origins.append(last)
    return origins


def _parameter_device(model: RealAiNet) -> torch.device:
    return next(model.parameters()).device


def _score_windows_on_cpu(device: torch.device) -> bool:
    """One DirectML window can kill the process, and DirectML has no empty_cache.

    The no-grad scan then runs on CPU. Only the scalar logit comes back.
    The winning-window forward stays on DirectML. Its backward does not.
    """
    return device.type == "privateuseone"


def _cpu_scoring_model(model: RealAiNet) -> RealAiNet:
    # Weight init must not advance the training RNG that selects the window.
    with torch.random.fork_rng():
        copy = RealAiNet()
    copy.load_state_dict({key: value.detach().cpu() for key, value in model.state_dict().items()})
    copy.train(model.training)
    return copy


def _one_window(image: torch.Tensor, y: int, x: int) -> torch.Tensor:
    return image[:, y : y + REGION_SIZE, x : x + REGION_SIZE].unsqueeze(0)


def _scalar_from_window(model: RealAiNet, crop: torch.Tensor) -> float:
    """Forward one window. The logit tensor is dropped; the caller drops the crop."""
    logit = model(crop)
    value = float(logit.detach().reshape(()).item())
    del logit
    return value


def _best_window(
    image: torch.Tensor, windows: list[tuple[int, int]], scorer: RealAiNet, on_cpu: bool
) -> tuple[tuple[int, int], float]:
    """Highest AI logit. Each window's crop and logit are gone before the next."""
    best_value: float | None = None
    best_origin: tuple[int, int] | None = None
    with torch.no_grad():
        for start in range(0, len(windows), REGION_CHUNK):
            for y, x in windows[start : start + REGION_CHUNK]:
                crop = _one_window(image, y, x)
                if on_cpu:
                    hosted = crop.detach().cpu()
                    del crop
                    value = _scalar_from_window(scorer, hosted)
                    del hosted
                else:
                    value = _scalar_from_window(scorer, crop)
                    del crop
                if best_value is None or value > best_value:
                    best_value = value
                    best_origin = (y, x)
    if best_origin is None or best_value is None:
        raise RuntimeError("No regions to score.")
    return best_origin, best_value


def _scalar_on_device(value: float, device: torch.device) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.float32).to(device=device)


def _log_window_count(window_count: int) -> float:
    """Natural log of the window count. The image score subtracts this from the max logit."""
    if window_count < 1:
        raise RuntimeError("No regions to score.")
    return math.log(window_count)


def image_logits(model: RealAiNet, images: torch.Tensor) -> torch.Tensor:
    """Return max AI logit minus log(window count) for each image.

    `images` is (N, 4, H, W). Windows are forwarded one at a time and not
    stacked. The label stays the image label. Train, val, test, and predict
    all use this corrected score.

    Eval returns that scalar and does not run a second pass. On DirectML the
    no-grad scan runs on CPU and only that scalar moves back. The training
    step does not backward this whole batch; see backward_winning_windows.
    """
    if images.ndim != 4:
        raise ValueError(f"Expected NCHW, got {tuple(images.shape)}")
    batch, _, height, width = images.shape
    windows = [(y, x) for y in region_origins(height) for x in region_origins(width)]
    if not windows:
        raise RuntimeError("No regions to score.")
    bias = _log_window_count(len(windows))
    on_cpu = _score_windows_on_cpu(_parameter_device(model))
    scorer = _cpu_scoring_model(model) if on_cpu else model
    scores = []
    try:
        for index in range(batch):
            image = images[index]
            (y, x), value = _best_window(image, windows, scorer, on_cpu)
            if model.training:
                scores.append(model(_one_window(image, y, x))[0] - bias)
            else:
                scores.append(_scalar_on_device(value - bias, image.device))
        return torch.stack(scores)
    finally:
        if on_cpu:
            del scorer


def _backward_on_cpu(device: torch.device) -> bool:
    """DirectML keeps the winning-window forward. Backward of that window is on CPU."""
    return device.type == "privateuseone"


def _per_image_loss(criterion: nn.Module, logit: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """BCE of one image. Mean reduction over one element is that image's loss."""
    target = label.detach().to(device=logit.device, dtype=logit.dtype).reshape(1)
    return criterion(logit.reshape(1), target)


def _add_grads(destination: RealAiNet, source: RealAiNet) -> None:
    """Add source grads onto destination, then drop the source grads."""
    incoming = {name: param.grad for name, param in source.named_parameters()}
    for name, dest in destination.named_parameters():
        src_grad = incoming[name]
        if src_grad is None:
            continue
        grad = src_grad.detach().to(device=dest.device, dtype=dest.dtype).clone()
        if dest.grad is None:
            dest.grad = grad
        else:
            dest.grad.add_(grad)
    source.zero_grad(set_to_none=True)


def backward_winning_windows(
    model: RealAiNet, images: torch.Tensor, labels: torch.Tensor, criterion: nn.Module
) -> float:
    """Backward one winning 128px window at a time and return the mean loss.

    The image score is that window's AI logit minus log(window count). Loss is
    the mean of the per-image BCEWithLogitsLoss values, and gradients are divided by the batch
    so one optimizer step matches a single batched backward. On DirectML the
    forward runs on privateuseone without a graph; the backward replay runs on
    CPU. Other devices forward and backward on the model device, still one
    image at a time, so a batch of graphs is never kept.
    """
    if images.ndim != 4:
        raise ValueError(f"Expected NCHW, got {tuple(images.shape)}")
    batch = int(images.shape[0])
    if labels.shape[0] != batch:
        raise ValueError(f"Expected {batch} labels, got {tuple(labels.shape)}")
    if batch == 0:
        raise RuntimeError("No images to train.")
    _, _, height, width = images.shape
    windows = [(y, x) for y in region_origins(height) for x in region_origins(width)]
    if not windows:
        raise RuntimeError("No regions to score.")
    bias = _log_window_count(len(windows))
    device = _parameter_device(model)
    scan_on_cpu = _score_windows_on_cpu(device)
    replay_on_cpu = _backward_on_cpu(device)
    cpu_model = _cpu_scoring_model(model) if scan_on_cpu or replay_on_cpu else None
    scanner = cpu_model if scan_on_cpu and cpu_model is not None else model
    total = 0.0
    try:
        for index in range(batch):
            image = images[index]
            (y, x), _value = _best_window(image, windows, scanner, scan_on_cpu)
            crop = _one_window(image, y, x)
            if replay_on_cpu:
                if cpu_model is None:
                    raise RuntimeError("CPU backward needs a CPU copy of the model.")
                state = torch.get_rng_state()
                with torch.no_grad():
                    forwarded = model(crop)
                    del forwarded
                torch.set_rng_state(state)
                hosted = crop.detach().cpu()
                del crop
                logit = cpu_model(hosted) - bias
                loss_i = _per_image_loss(criterion, logit, labels[index])
                (loss_i / batch).backward()
                _add_grads(model, cpu_model)
                total += float(loss_i.detach().item())
                del hosted, logit, loss_i
            else:
                logit = model(crop) - bias
                loss_i = _per_image_loss(criterion, logit, labels[index])
                (loss_i / batch).backward()
                total += float(loss_i.detach().item())
                del crop, logit, loss_i
        return total / batch
    finally:
        if cpu_model is not None:
            del cpu_model


def pick_device() -> torch.device:
    """torch_directml.device() when that import works, else CUDA, else CPU."""
    try:
        import torch_directml
    except ImportError:
        torch_directml = None
    if torch_directml is not None:
        return torch_directml.device()
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def pin_memory_for(device: torch.device) -> bool:
    """Pinned CPU memory is for CUDA copies. DirectML cannot use it."""
    return device.type == "cuda"


def non_blocking_for(device: torch.device) -> bool:
    """DirectML transfers must be blocking. CPU and CUDA keep non_blocking."""
    return device.type != "privateuseone"


def _checkpoint_state(model: RealAiNet) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _write_checkpoint(state: dict[str, torch.Tensor], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f"{path.name}.tmp"
    torch.save(state, temporary)
    temporary.replace(path)


def new_run_checkpoint_path(folder: Path | None = None, now: datetime | None = None) -> Path:
    """One new checkpoints/run-YYYYMMDD-HHMMSS.pt per training run.

    If that name already exists, add a numeric suffix instead of overwriting it.
    """
    folder = CHECKPOINT_PATH.parent if folder is None else folder
    folder.mkdir(parents=True, exist_ok=True)
    stamp = (datetime.now() if now is None else now).strftime("%Y%m%d-%H%M%S")
    path = folder / f"run-{stamp}.pt"
    extra = 2
    while path.exists():
        path = folder / f"run-{stamp}-{extra}.pt"
        extra += 1
    return path


def save_checkpoint(model: RealAiNet, path: Path = CHECKPOINT_PATH) -> None:
    _write_checkpoint(_checkpoint_state(model), path)


def save_best_weights(model: RealAiNet, run_path: Path, best_path: Path = CHECKPOINT_PATH) -> None:
    """Write this run's best weights to run_path and to best.pt."""
    state = _checkpoint_state(model)
    _write_checkpoint(state, run_path)
    _write_checkpoint(state, best_path)


def load_checkpoint(path: Path, device: torch.device) -> RealAiNet:
    if not path.is_file():
        raise SystemExit(f"Checkpoint not found: {path}")
    # torch-directml rejects map_location=privateuseone:0 inside torch.load.
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    model = RealAiNet()
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
