"""Image loading, hashing and pixel-size calibration.

Normalisation is fixed per dtype (uint16 / 257, float 0..1 * 255, other
integers by their dtype maximum), never by each image's own maximum, so scans
stay comparable.  ``px_per_mm`` comes from DPI metadata and/or the detected
plate footprint (the plate is a ruler); the source is always recorded.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np

PathLike = Union[str, Path]
MM_PER_INCH = 25.4
IMAGE_SUFFIXES = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")


@dataclass
class LoadedImage:
    array: np.ndarray  # (H, W, 3) uint8 RGB
    path: str
    sha256: str
    dpi: Optional[float] = None

    @property
    def height(self) -> int:
        return int(self.array.shape[0])

    @property
    def width(self) -> int:
        return int(self.array.shape[1])


def file_sha256(path: PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == bool:
        return arr.astype(np.uint8) * 255
    if arr.dtype == np.uint16:
        return ((arr.astype(np.uint32) + 128) // 257).astype(np.uint8)
    if np.issubdtype(arr.dtype, np.floating):
        a = np.nan_to_num(arr.astype(np.float32))
        if a.size and float(a.max()) <= 1.0:
            a = a * 255.0
        return np.clip(np.rint(a), 0, 255).astype(np.uint8)
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        a = (arr.astype(np.float64) - max(info.min, 0)) / float(info.max - max(info.min, 0)) * 255.0
        return np.clip(np.rint(a), 0, 255).astype(np.uint8)
    raise ValueError(f"Unsupported image dtype {arr.dtype}")


def to_rgb_uint8(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        arr = arr[:, :, :3]
    else:
        raise ValueError(f"Unsupported image shape {arr.shape}")
    return np.ascontiguousarray(to_uint8(arr))


def _tiff_dpi(path: str) -> Optional[float]:
    try:
        import tifffile

        with tifffile.TiffFile(path) as tif:
            tags = tif.pages[0].tags
            xres = tags.get("XResolution")
            unit = tags.get("ResolutionUnit")
            if xres is None:
                return None
            val = xres.value
            num, den = (val if isinstance(val, tuple) else (val, 1))
            res = float(num) / float(den or 1)
            unit_val = int(getattr(unit.value, "value", unit.value)) if unit is not None else 2
            if unit_val == 3:  # per centimetre
                res *= 2.54
            elif unit_val == 1:  # no absolute unit
                return None
            return res if res > 1 else None
    except Exception:
        return None


def read_dpi(path: PathLike) -> Optional[float]:
    path = str(path)
    if path.lower().endswith((".tif", ".tiff")):
        dpi = _tiff_dpi(path)
        if dpi:
            return dpi
    try:
        from PIL import Image

        with Image.open(path) as im:
            dpi = im.info.get("dpi")
        if dpi:
            x = float(dpi[0])
            return x if x > 1 else None
    except Exception:
        pass
    return None


def _read_array(path: str) -> np.ndarray:
    if path.lower().endswith((".tif", ".tiff")):
        try:
            import tifffile

            return tifffile.imread(path)
        except ImportError:
            pass
    from PIL import Image

    with Image.open(path) as im:
        if im.mode not in ("RGB", "L", "I;16", "I;16B", "RGBA", "I", "F"):
            im = im.convert("RGB")
        return np.asarray(im)


def load_image(path: PathLike) -> LoadedImage:
    path = str(path)
    return LoadedImage(
        array=to_rgb_uint8(_read_array(path)),
        path=path,
        sha256=file_sha256(path),
        dpi=read_dpi(path),
    )


def list_images(paths) -> list[Path]:
    """Expand files/folders into a sorted list of scan images."""
    out: list[Path] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out.extend(sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_SUFFIXES and q.is_file()))
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(f"Not found: {p}")
    return out


@dataclass
class Calibration:
    px_per_mm: float
    source: str  # dpi | plate_geometry | config
    dpi_px_per_mm: Optional[float] = None
    plate_px_per_mm: Optional[float] = None
    mismatch: bool = False


def calibrate(
    dpi: Optional[float],
    plate_px_per_mm: Optional[float],
    tolerance: float = 0.05,
    override_px_per_mm: Optional[float] = None,
) -> Calibration:
    """Pick px/mm: config override > DPI (if the plate agrees) > plate geometry.

    A DPI that disagrees with the measured plate by more than ``tolerance`` (for
    example a 72-dpi default written by an editor) loses to the plate, and the
    mismatch is reported so QC can flag ``plate_scale_mismatch``.
    """
    dpi_ppm = dpi / MM_PER_INCH if dpi else None
    if override_px_per_mm:
        mismatch = bool(plate_px_per_mm and abs(plate_px_per_mm / override_px_per_mm - 1) > tolerance)
        return Calibration(float(override_px_per_mm), "config", dpi_ppm, plate_px_per_mm, mismatch)
    if dpi_ppm and plate_px_per_mm:
        if abs(plate_px_per_mm / dpi_ppm - 1) <= tolerance:
            return Calibration(dpi_ppm, "dpi", dpi_ppm, plate_px_per_mm, False)
        return Calibration(plate_px_per_mm, "plate_geometry", dpi_ppm, plate_px_per_mm, True)
    if dpi_ppm:
        return Calibration(dpi_ppm, "dpi", dpi_ppm, None, False)
    if plate_px_per_mm:
        return Calibration(plate_px_per_mm, "plate_geometry", None, plate_px_per_mm, False)
    raise ValueError("Cannot calibrate px/mm: no DPI metadata and no plate detected")
