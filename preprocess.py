"""Train and predict share this preprocess.

Decode, short-side center square crop (no stretch), bilinear resize to 768,
JPEG quality 90, decode again, scale pixels by 1/255 into [0, 1], then append
one fixed high-frequency residual channel.
"""

from __future__ import annotations

import hashlib
import io
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

IMAGE_SIZE = 768
JPEG_QUALITY = 90
GAUSSIAN_SIZE = 5
GAUSSIAN_SIGMA = 1.0
FEATHER_MIN = 10
FEATHER_MAX = 20
# One folder per resize. A different IMAGE_SIZE never reads the other folder.
CACHE_ROOT = Path(__file__).resolve().parent / "cache"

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


def border_feather_alpha(size: int, feather: int) -> torch.Tensor:
    """1 in the interior, 0 at the outer edge, linear across `feather` pixels."""
    if feather < 1:
        raise ValueError(f"feather must be at least 1, got {feather}")
    if size < 2:
        raise ValueError(f"image is too small to feather, got {size}")
    ys = torch.arange(size)
    xs = torch.arange(size)
    dist_y = torch.minimum(ys, size - 1 - ys).view(size, 1)
    dist_x = torch.minimum(xs, size - 1 - xs).view(1, size)
    dist = torch.minimum(dist_y, dist_x).to(torch.float32)
    return (dist / float(feather)).clamp(0, 1)


def mixed_pixel_mask(alpha: torch.Tensor) -> torch.Tensor:
    """1 where both photos contribute. Alpha 0 or 1 is one photo, so those pixels are 0."""
    return ((alpha > 0) & (alpha < 1)).to(dtype=torch.float32)


def blend_pixel_mask(size: int, feather: int) -> torch.Tensor:
    """Pixel labels for a border blend. Same alpha as `blend_real_border`."""
    return mixed_pixel_mask(border_feather_alpha(size, feather))


def patch_pixel_mask(size: int, top: int, left: int, side: int, feather: int) -> torch.Tensor:
    """Pixel labels for a feathered patch.

    The mixed ring inside the patch is 1. The pure patch interior, the patch edge
    where the base shows through, and every pixel outside the patch are 0.
    """
    if side < 1 or top < 0 or left < 0 or top + side > size or left + side > size:
        raise ValueError(f"Patch {(top, left, side)} does not fit in {size}.")
    mask = torch.zeros(size, size, dtype=torch.float32)
    mask[top : top + side, left : left + side] = mixed_pixel_mask(border_feather_alpha(side, feather))
    return mask


def _edge_from_others(others: list[torch.Tensor]) -> torch.Tensor:
    """Photos that show through the border. Two extras blend by which edge is nearer."""
    if not others:
        raise ValueError("A real mix needs another RAISE image.")
    if len(others) == 1:
        return others[0]
    first, second = others[0], others[1]
    _, height, width = first.shape
    yy = torch.arange(height, dtype=torch.float32).view(height, 1)
    xx = torch.arange(width, dtype=torch.float32).view(1, width)
    dist_tb = torch.minimum(yy, (height - 1) - yy)
    dist_lr = torch.minimum(xx, (width - 1) - xx)
    # Left and right lean on the second photo. Top and bottom lean on the first.
    weight_second = (dist_tb + 1.0) / (dist_tb + dist_lr + 2.0)
    return first * (1.0 - weight_second) + second * weight_second


def blend_real_border(center: torch.Tensor, others: list[torch.Tensor], feather: int) -> torch.Tensor:
    """Keep the center photo and fade only the border into the other RAISE photos.

    Pixel labels use `mixed_pixel_mask` on this same alpha: 1 only where both photos contribute.
    """
    edge = _edge_from_others(others)
    alpha = border_feather_alpha(center.shape[-1], feather)
    return center * alpha + edge * (1.0 - alpha)


def draw_patch(rng, image_size: int, feather: int) -> tuple[int, int, int]:
    """A patch that covers part of the image, with room for the same feather."""
    max_side = max(1, image_size // 2)
    min_side = min(2 * feather + 1, max_side)
    side = rng.randint(min_side, max_side)
    top = rng.randint(0, image_size - side)
    left = rng.randint(0, image_size - side)
    return top, left, side


def cover_with_patch(
    base: torch.Tensor,
    source: torch.Tensor,
    top: int,
    left: int,
    side: int,
    feather: int,
) -> torch.Tensor:
    """Cover part of `base` with `source`, feathering only the patch border.

    Pixel labels use `patch_pixel_mask` on this same alpha.
    """
    covered = base.clone()
    patch = source[:, top : top + side, left : left + side]
    alpha = border_feather_alpha(side, feather)
    current = covered[:, top : top + side, left : left + side]
    covered[:, top : top + side, left : left + side] = patch * alpha + current * (1.0 - alpha)
    return covered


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


def cache_file_for(path: Path, image_size: int = IMAGE_SIZE) -> Path:
    """cache/<image_size>/<hash>.pt, one file per source image at this size."""
    resolved = str(path.expanduser().resolve())
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()
    return CACHE_ROOT / str(image_size) / f"{digest}.pt"


def _read_cached_input(path: Path) -> torch.Tensor | None:
    file = cache_file_for(path)
    if not file.is_file():
        return None
    try:
        try:
            loaded = torch.load(file, map_location="cpu", weights_only=True)
        except TypeError:
            loaded = torch.load(file, map_location="cpu")
    except Exception:
        return None
    if not isinstance(loaded, torch.Tensor):
        return None
    if loaded.dtype != torch.float32 or tuple(loaded.shape) != (4, IMAGE_SIZE, IMAGE_SIZE):
        return None
    return loaded.contiguous()


def _write_cached_input(path: Path, tensor: torch.Tensor) -> None:
    file = cache_file_for(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.parent / f"{file.name}.tmp"
    torch.save(tensor.detach().cpu().contiguous(), temporary)
    temporary.replace(file)


def _decode_input(path: Path) -> torch.Tensor:
    """Decode one image. Raises if the file is truncated or otherwise unreadable."""
    with warnings.catch_warnings():
        # A truncated TIFF can warn and then raise. The caller prints the path once.
        warnings.simplefilter("ignore", UserWarning)
        with Image.open(path) as image:
            oriented = ImageOps.exif_transpose(image)
            if oriented is None:
                raise OSError(f"Could not decode {path}")
            return preprocess_pil(oriented)


def load_input(path: Path) -> torch.Tensor:
    """Return the 4-channel tensor the model sees.

    The first read decodes the image and saves that tensor under cache/<IMAGE_SIZE>/.
    Later reads load the file and do not open the image again.
    """
    cached = _read_cached_input(path)
    if cached is not None:
        return cached
    tensor = _decode_input(path)
    try:
        _write_cached_input(path, tensor)
    except OSError:
        return tensor
    return tensor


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
