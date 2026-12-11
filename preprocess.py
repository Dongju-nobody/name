"""Train and predict share this preprocess.

Decode, short-side center square crop (no stretch), bilinear resize to 512,
JPEG quality 90, decode again, scale pixels by 1/255 into [0, 1], then append
one fixed high-frequency residual channel.
"""

from __future__ import annotations

import io
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

IMAGE_SIZE = 512
JPEG_QUALITY = 90
GAUSSIAN_SIZE = 5
GAUSSIAN_SIGMA = 1.0

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}

_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


def _gaussian_kernel(size: int = GAUSSIAN_SIZE, sigma: float = GAUSSIAN_SIGMA) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32) - (size // 2)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    kernel = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    return kernel.view(1, 1, size, size)


# Fixed filter. Not an nn.Parameter, so it is never learned and is identical at predict time.
GAUSSIAN_KERNEL = _gaussian_kernel()


def list_images(folder: Path) -> list[Path]:
    """Every image in this folder and all subfolders, as one list.

    Subfolder names are not classes. For the AI folder, dalle3, firefly,
    stable-diffusion-xl, midjourney-v5, and the rest share one label.
    """
    folder = folder.expanduser()
    if not folder.is_dir():
        raise SystemExit(f"Not a folder: {folder}")
    images: list[Path] = []
    # rglob walks the whole tree, not only the top folder.
    for path in folder.rglob("*"):
        relative = path.relative_to(folder)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(path)
    images.sort(key=lambda path: str(path).lower())
    if not images:
        raise SystemExit(f"No images found in {folder}")
    return images


def center_square(image: Image.Image) -> Image.Image:
    """Crop the largest centered square. Do not stretch the short side."""
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def _plain_rgb(image: Image.Image) -> Image.Image:
    """RGB pixels only, so a later JPEG save cannot reapply stale EXIF orientation."""
    rgb = image.convert("RGB")
    return Image.frombytes("RGB", rgb.size, rgb.tobytes())


def jpeg_roundtrip(image: Image.Image) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY, subsampling=2)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        decoded.load()
        rgb = decoded.convert("RGB")
        rgb.load()
        return Image.frombytes("RGB", rgb.size, rgb.tobytes())


def high_frequency_residual(rgb: torch.Tensor) -> torch.Tensor:
    """Append grayscale minus a fixed Gaussian blur of that grayscale.

    Blur is linear, so this matches blurring each RGB channel and then taking the mean.
    `rgb` is (3, H, W) in [0, 1]. The result is (4, H, W).
    """
    if rgb.ndim != 3 or rgb.shape[0] != 3:
        raise ValueError(f"Expected RGB shaped (3, H, W), got {tuple(rgb.shape)}")
    gray = rgb.mean(dim=0, keepdim=True)  # (1, H, W)
    pad = GAUSSIAN_SIZE // 2
    padded = F.pad(gray.unsqueeze(0), (pad, pad, pad, pad), mode="reflect")
    blurred = F.conv2d(padded, GAUSSIAN_KERNEL).squeeze(0)
    residual = gray - blurred
    return torch.cat([rgb, residual], dim=0)


def preprocess_pil(image: Image.Image) -> torch.Tensor:
    image = _plain_rgb(image)
    image = center_square(image)
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), _BILINEAR)
    image = jpeg_roundtrip(image)
    array = np.asarray(image, dtype=np.float32) / 255.0
    rgb = torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1).contiguous()
    tensor = high_frequency_residual(rgb)
    if tensor.shape != (4, IMAGE_SIZE, IMAGE_SIZE):
        raise RuntimeError(f"Preprocess produced {tuple(tensor.shape)}")
    return tensor


def load_input(path: Path) -> torch.Tensor:
    """Decode one image. Raises if the file is truncated or otherwise unreadable."""
    with warnings.catch_warnings():
        # A truncated TIFF can warn and then raise. The caller prints the path once.
        warnings.simplefilter("ignore", UserWarning)
        with Image.open(path) as image:
            oriented = ImageOps.exif_transpose(image)
            if oriented is None:
                raise OSError(f"Could not decode {path}")
            return preprocess_pil(oriented)


def drop_unreadable(paths: list[Path]) -> list[Path]:
    """Open every file the way training does, drop failures, print each path once."""
    kept: list[Path] = []
    reported: set[str] = set()
    for path in paths:
        try:
            load_input(path)
        except Exception:
            key = str(path)
            if key not in reported:
                print(f"skipped {path}", flush=True)
                reported.add(key)
            continue
        kept.append(path)
    return kept
