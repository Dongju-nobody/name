"""Small conv/pool network for real vs AI images.

Stride-2 convolutions and max pools shrink the input quickly so a batch of 8
fits in limited GPU memory. The head pools whatever map that backbone emits
down to 4x4, then uses the same Linear 1024 to 128. The module returns logits.
Sigmoid is applied only for metrics and prediction, because the loss is
BCEWithLogitsLoss.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

CHECKPOINT_PATH = Path(__file__).resolve().parent / "checkpoints" / "best.pt"

# 512 ends at 4x4 and 768 ends at 6x6. The pool below makes both 4x4x64.
FEATURE_CHANNELS = 64
FEATURE_SIZE = 4
# 128 keeps a ~64px patch from being averaged across the whole 768 image.
# Stride 64 overlaps so a patch on a boundary still sits inside some region.
REGION_SIZE = 128
REGION_STRIDE = 64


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
        return self.head(self.backbone(inputs)).squeeze(1)


def region_origins(length: int, region: int = REGION_SIZE, stride: int = REGION_STRIDE) -> list[int]:
    """Window starts. The last window is flush with the far edge."""
    if length <= region:
        return [0]
    origins = list(range(0, length - region + 1, stride))
    last = length - region
    if origins[-1] != last:
        origins.append(last)
    return origins


def image_logits(model: RealAiNet, images: torch.Tensor) -> torch.Tensor:
    """Score overlapping regions and return the maximum AI logit per image.

    `images` is (N, 4, H, W). The label stays the image label. Train, val, test,
    and predict all use this score.
    """
    if images.ndim != 4:
        raise ValueError(f"Expected NCHW, got {tuple(images.shape)}")
    _, _, height, width = images.shape
    ys = region_origins(height)
    xs = region_origins(width)
    crops = [images[:, :, y : y + REGION_SIZE, x : x + REGION_SIZE] for y in ys for x in xs]
    regions = torch.stack(crops, dim=1)
    batch, count, channels, region, _ = regions.shape
    logits = model(regions.reshape(batch * count, channels, region, region))
    return logits.view(batch, count).max(dim=1).values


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
