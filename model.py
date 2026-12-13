"""Small conv/pool network for real vs AI images.

Each 64px window is forwarded alone. The backbone ends at a 4x4 map, one cell
per 16x16 pixels. The head repeats that cell onto those pixels and fuses it
with stride-1 features of the window, then returns one logit per pixel.
Sigmoid is applied only for metrics and prediction, because the loss is
BCEWithLogitsLoss.

DirectML rejects tensors above 4D, and adaptive_avg_pool2d returns NaN when
asked to upsample a 1x1 map. This head does neither: the repeat stays 4D, and
the last backbone convolutions keep the 4x4 grid instead of collapsing to 1x1.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

CHECKPOINT_PATH = Path(__file__).resolve().parent / "checkpoints" / "best.pt"

# A 64px window ends at 4x4x64. Each cell is repeated onto a 16x16 tile.
FEATURE_CHANNELS = 64
FEATURE_SIZE = 4
# Non-overlapping windows. Stride 64 steps to the next one. A 768 image is 12 by 12.
REGION_SIZE = 64
REGION_STRIDE = 64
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
            # Stride 1 keeps the 4x4 grid. Stride 2 would collapse a 64px window to 1x1.
            nn.Conv2d(32, FEATURE_CHANNELS, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(FEATURE_CHANNELS, FEATURE_CHANNELS, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        # Same padding: local feature (i, j) is centered on window pixel (i, j).
        self.local = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        # 1x1 fuse does not shift the grid. Dropout stays at 0.3.
        self.fuse = nn.Sequential(
            nn.Dropout2d(p=0.3),
            nn.Conv2d(FEATURE_CHANNELS + 16, 1, kernel_size=1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return one logit per window pixel. Shape is (N, H, W), no sigmoid.

        For a 64px window, H and W are 64. Logit (i, j) is the score for pixel
        (i, j) of that window. Backbone cell (i // 16, j // 16) is repeated onto
        the 16x16 tile that contains (i, j), then fused with the local features
        centered on (i, j).
        """
        if inputs.ndim != 4:
            raise ValueError(f"Expected NCHW, got {tuple(inputs.shape)}")
        features = self.backbone(inputs)
        if features.ndim != 4:
            raise RuntimeError(f"Expected NCHW features, got {tuple(features.shape)}")
        feat_h, feat_w = int(features.shape[-2]), int(features.shape[-1])
        in_h, in_w = int(inputs.shape[-2]), int(inputs.shape[-1])
        if feat_h != FEATURE_SIZE or feat_w != FEATURE_SIZE:
            raise RuntimeError(
                f"A {REGION_SIZE}px window should end at {FEATURE_SIZE}x{FEATURE_SIZE}, "
                f"got {tuple(features.shape)}"
            )
        if in_h % feat_h != 0 or in_w % feat_w != 0:
            raise RuntimeError(
                f"Window {in_h}x{in_w} is not an integer multiple of the {feat_h}x{feat_w} map."
            )
        # Repeat, not adaptive pool. A 1x1 adaptive upsample is NaN on DirectML.
        context = _repeat_cells(features, in_h // feat_h, in_w // feat_w)
        local = self.local(inputs)
        if context.shape[0] != local.shape[0] or context.shape[-2:] != local.shape[-2:]:
            raise RuntimeError(
                f"Context {tuple(context.shape)} does not line up with local features {tuple(local.shape)}"
            )
        logits = self.fuse(torch.cat([context, local], dim=1))
        if int(logits.shape[1]) != 1 or logits.shape[-2:] != inputs.shape[-2:]:
            raise RuntimeError(
                f"Logit map {tuple(logits.shape)} is not aligned to the window {tuple(inputs.shape)}"
            )
        return logits[:, 0]


def assert_cell_repeat_alignment() -> None:
    """Cell (r, c) is copied onto pixels [16r:16r+16, 16c:16c+16] and nowhere else."""
    cells = torch.arange(FEATURE_SIZE * FEATURE_SIZE, dtype=torch.float32).reshape(
        1, 1, FEATURE_SIZE, FEATURE_SIZE
    )
    factor = REGION_SIZE // FEATURE_SIZE
    expanded = _repeat_cells(cells, factor, factor)
    if expanded.ndim != 4 or tuple(expanded.shape) != (1, 1, REGION_SIZE, REGION_SIZE):
        raise SystemExit(f"Cell repeat is not a 4D 64x64 map: {tuple(expanded.shape)}")
    for i in range(REGION_SIZE):
        for j in range(REGION_SIZE):
            got = float(expanded[0, 0, i, j])
            expect = float(cells[0, 0, i // factor, j // factor])
            if got != expect:
                raise SystemExit(f"Pixel ({i}, {j}) repeats cell {got}, expected {expect}.")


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


def assert_finite_region_loss(model: RealAiNet) -> None:
    """One finite 64px window must produce a finite 64x64 logit map and pixel BCE."""
    training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        window = torch.linspace(0, 1, 4 * REGION_SIZE * REGION_SIZE, dtype=torch.float32)
        window = window.reshape(1, 4, REGION_SIZE, REGION_SIZE).to(device)
        target = torch.zeros(REGION_SIZE, REGION_SIZE, device=device)
        target[:10, :] = 1
        with torch.no_grad():
            logits = model(window)
            loss = F.binary_cross_entropy_with_logits(logits.reshape(-1), target.reshape(-1))
        if tuple(logits.shape) != (1, REGION_SIZE, REGION_SIZE):
            raise SystemExit(f"Expected a 64x64 logit map, got {tuple(logits.shape)}.")
        if not torch.isfinite(logits).all() or not torch.isfinite(loss):
            raise SystemExit("Pixel scoring produced a non-finite loss on a finite window.")
        print(f"pixel loss check: {float(loss.detach().cpu()):.4f}", flush=True)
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

    The no-grad scan then runs on CPU. The logit map comes back. The training
    forward of a selected window stays on DirectML. Its backward does not.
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


def _map_from_window(model: RealAiNet, crop: torch.Tensor) -> torch.Tensor:
    """Forward one window. Return a CPU (64, 64) logit map and drop the crop's logits."""
    logit = model(crop)
    if tuple(logit.shape) != (1, REGION_SIZE, REGION_SIZE):
        raise RuntimeError(f"Expected one {REGION_SIZE}x{REGION_SIZE} map, got {tuple(logit.shape)}")
    value = logit.detach().to(device="cpu", dtype=torch.float32).reshape(REGION_SIZE, REGION_SIZE).contiguous()
    del logit
    return value


def _window_values(
    image: torch.Tensor, windows: list[tuple[int, int]], scorer: RealAiNet, on_cpu: bool
) -> list[torch.Tensor]:
    """One 64x64 logit map per window. Each crop is released before the next window."""
    values: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(windows), REGION_CHUNK):
            for y, x in windows[start : start + REGION_CHUNK]:
                crop = _one_window(image, y, x)
                if on_cpu:
                    hosted = crop.detach().cpu()
                    del crop
                    values.append(_map_from_window(scorer, hosted))
                    del hosted
                else:
                    values.append(_map_from_window(scorer, crop))
                    del crop
    if len(values) != len(windows):
        raise RuntimeError("No regions to score.")
    return values


def _window_grid(images: torch.Tensor) -> list[tuple[int, int]]:
    if images.ndim != 4:
        raise ValueError(f"Expected NCHW, got {tuple(images.shape)}")
    _batch, _, height, width = images.shape
    windows = [(y, x) for y in region_origins(height) for x in region_origins(width)]
    if not windows:
        raise RuntimeError("No regions to score.")
    return windows


def window_logits(model: RealAiNet, images: torch.Tensor) -> torch.Tensor:
    """Return every window's pixel logits. Shape is (N, windows, 64, 64).

    `images` is (N, 4, H, W). Map entry (i, j) is the logit for pixel (i, j)
    of that window. Windows are forwarded one at a time and not stacked.
    Validation and test score these pixels. The training loss does not use
    this full scan. On DirectML the scan runs on CPU and the maps move back.
    """
    windows = _window_grid(images)
    on_cpu = _score_windows_on_cpu(_parameter_device(model))
    scorer = _cpu_scoring_model(model) if on_cpu else model
    rows = []
    try:
        for index in range(images.shape[0]):
            image = images[index]
            values = _window_values(image, windows, scorer, on_cpu)
            # Build on CPU, then move. DirectML rejects some constructors on its device.
            rows.append(torch.stack(values).to(device=image.device))
        return torch.stack(rows)
    finally:
        if on_cpu:
            del scorer


def window_targets(pixel_labels: torch.Tensor) -> torch.Tensor:
    """Crop pixel labels into the same window order as `window_logits`.

    `pixel_labels` is (N, H, W). The result is (N, windows, 64, 64). Entry
    (i, j) of a window that starts at (y, x) is pixel label (y + i, x + j).
    """
    if pixel_labels.ndim != 3:
        raise ValueError(f"Expected NHW labels, got {tuple(pixel_labels.shape)}")
    batch, height, width = pixel_labels.shape
    windows = [(y, x) for y in region_origins(height) for x in region_origins(width)]
    if not windows:
        raise RuntimeError("No regions to score.")
    rows = []
    for index in range(batch):
        crops = [
            pixel_labels[index, y : y + REGION_SIZE, x : x + REGION_SIZE] for y, x in windows
        ]
        rows.append(torch.stack(crops))
    return torch.stack(rows)


def image_logits(model: RealAiNet, images: torch.Tensor) -> torch.Tensor:
    """Return the maximum pixel logit for each image.

    Prediction of a later unseen photo uses this score, so one high pixel
    makes the image AI. Validation and test score every pixel instead, and
    training does not use this maximum. On DirectML the scan runs on CPU.
    """
    maps = window_logits(model, images)
    return maps.reshape(maps.shape[0], -1).amax(dim=1)


def _backward_on_cpu(device: torch.device) -> bool:
    """DirectML keeps the window forward. Backward of that window is on CPU."""
    return device.type == "privateuseone"


def _sample_loss(criterion: nn.Module, logit: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Mean BCE over the pixels of one window. Logit (i, j) pairs with mask (i, j)."""
    target = label.detach().to(device=logit.device, dtype=logit.dtype).reshape(-1)
    flat = logit.reshape(-1)
    if flat.shape != target.shape:
        raise RuntimeError(
            f"Logit map has {flat.numel()} pixels and the mask crop has {target.numel()}."
        )
    return criterion(flat, target)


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


def backward_window_samples(
    model: RealAiNet,
    images: torch.Tensor,
    pixel_labels: torch.Tensor,
    criterion: nn.Module,
    window_mask: torch.Tensor,
) -> float:
    """Backward each selected 64px window and return the mean pixel BCE.

    `pixel_labels` is (N, H, W). `window_mask` is (N, windows). A window enters
    the loss only where the mask is true. Inside that window the loss is the
    mean BCE over its 64x64 pixels, logit (i, j) against mask (y + i, x + j).
    Every selected window has the same pixel count, so dividing by the window
    count matches one mean over those pixels. This does not use the image-level
    maximum. On DirectML each selected window is forwarded on privateuseone
    without a graph and backpropped on CPU. Other devices forward and backward
    on the model device, still one window at a time.
    """
    if images.ndim != 4:
        raise ValueError(f"Expected NCHW, got {tuple(images.shape)}")
    batch, _, height, width = images.shape
    if batch == 0:
        raise RuntimeError("No images to train.")
    if pixel_labels.ndim != 3 or tuple(pixel_labels.shape) != (batch, height, width):
        raise ValueError(
            f"Expected pixel labels {(batch, height, width)}, got {tuple(pixel_labels.shape)}"
        )
    windows = [(y, x) for y in region_origins(height) for x in region_origins(width)]
    if not windows:
        raise RuntimeError("No regions to score.")
    mask = window_mask.detach().to(device="cpu", dtype=torch.bool)
    if tuple(mask.shape) != (batch, len(windows)):
        raise ValueError(
            f"Expected window mask {(batch, len(windows))}, got {tuple(mask.shape)}"
        )
    chosen_per_image: list[list[int]] = []
    for index in range(batch):
        chosen_per_image.append(mask[index].nonzero(as_tuple=False).view(-1).tolist())
    count = sum(len(chosen) for chosen in chosen_per_image)
    if count == 0:
        return 0.0
    replay_on_cpu = _backward_on_cpu(_parameter_device(model))
    cpu_model = _cpu_scoring_model(model) if replay_on_cpu else None
    total = 0.0
    try:
        for index in range(batch):
            image = images[index]
            for window_index in chosen_per_image[index]:
                y, x = windows[window_index]
                crop = _one_window(image, y, x)
                label = pixel_labels[index, y : y + REGION_SIZE, x : x + REGION_SIZE]
                if replay_on_cpu:
                    if cpu_model is None:
                        raise RuntimeError("CPU backward needs a CPU copy of the model.")
                    state = torch.get_rng_state()
                    with torch.no_grad():
                        forwarded = model(crop)
                        del forwarded
                    torch.set_rng_state(state)
                    hosted = crop.detach().cpu()
                    hosted_label = label.detach().cpu()
                    del crop
                    logit = cpu_model(hosted)
                    loss_i = _sample_loss(criterion, logit, hosted_label)
                    (loss_i / count).backward()
                    _add_grads(model, cpu_model)
                    total += float(loss_i.detach().item())
                    del hosted, hosted_label, logit, loss_i
                else:
                    logit = model(crop)
                    loss_i = _sample_loss(criterion, logit, label)
                    (loss_i / count).backward()
                    total += float(loss_i.detach().item())
                    del crop, logit, loss_i
        return total / count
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
