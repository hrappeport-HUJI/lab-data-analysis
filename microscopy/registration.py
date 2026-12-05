"""Field translations use (dy, dx) to map current native pixels into the reference."""
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation


def thumbnail(image, maximum=512):
    stride = max(1, int(np.ceil(max(image.shape) / maximum)))
    h, w = (n // stride * stride for n in image.shape)
    pixels = np.asarray(image[:h, :w], dtype=np.float32)
    return pixels.reshape(h // stride, stride, w // stride, stride).mean((1, 3)), stride


def sharpness(image):
    pixels, _ = thumbnail(image)
    pixels /= max(float(pixels.mean()), 1.)
    lap = float(ndimage.laplace(pixels).var())
    grad = float(np.mean(np.diff(pixels[:, ::2], axis=1)**2) +
                 np.mean(np.diff(pixels[::2], axis=0)**2)) if min(pixels.shape) >= 4 else 0.
    return lap, grad


@dataclass(frozen=True)
class Registration:
    reference_frame: int
    candidate: tuple | None = None
    accepted: tuple | None = None
    tile_support: int = 0
    residual_px: float | None = None
    confidence: str = "unknown"

    def row(self):
        return asdict(self)


def register(reference, current, scale, frame, upsample=4):
    if reference.shape != current.shape or min(reference.shape) < 8:
        return Registration(frame)
    a, b = (im - ndimage.gaussian_filter(im, 3) for im in (reference, current))
    if min(a.std(), b.std()) < 1e-6:
        return Registration(frame)
    # Whole-field coarse search, then check and refine on physically overlapping tiles.
    coarse = 2 if min(a.shape) >= 256 else 1
    ca, cb = (thumbnail(im, int(np.ceil(max(im.shape) / coarse)))[0] for im in (a, b))
    shift = phase_cross_correlation(ca, cb, normalization=None)[0] * coarse
    iy, ix = np.rint(shift).astype(int)
    candidate = tuple(float(x * scale) for x in shift)
    h, w = a.shape
    y, x = max(0, iy), max(0, ix)
    oh, ow = h - abs(iy), w - abs(ix)
    residuals = []
    for yy in (y, y + oh // 2):
        for xx in (x, x + ow // 2):
            ra = a[yy:yy + oh//2, xx:xx + ow//2]
            rb = b[yy-iy:yy-iy + oh//2, xx-ix:xx-ix + ow//2]
            if min(ra.shape) < 4 or min(ra.std(), rb.std()) < 1e-6:
                continue
            delta, error, _ = phase_cross_correlation(ra, rb, normalization=None, upsample_factor=upsample)
            if error < .96 and np.linalg.norm(delta) * scale <= max(6, 2*scale):
                residuals.append(delta)
    if len(residuals) < 3:
        return Registration(frame, candidate, tile_support=len(residuals))
    median = np.median(residuals, axis=0)
    accepted = tuple(float(v * scale) for v in (np.array([iy, ix]) + median))
    residual = float(np.median(np.linalg.norm(residuals - median, axis=1)) * scale)
    confidence = "low" if len(residuals) < 4 or np.hypot(*accepted) > 30 else "high"
    return Registration(frame, candidate, accepted, len(residuals), residual, confidence)
