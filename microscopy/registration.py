"""Field translations use (dy, dx) to map current native pixels into the reference."""
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage, fft
from skimage.registration import phase_cross_correlation


def thumbnail(image, maximum=512):
    stride = min(min(image.shape), max(1, int(np.ceil(max(image.shape) / maximum))))
    h, w = (n // stride * stride for n in image.shape)
    pixels = np.asarray(image[:h, :w], dtype=np.float32)
    return pixels.reshape(h // stride, stride, w // stride, stride).mean((1, 3)), stride


def sharpness(image):
    pixels, _ = thumbnail(image)
    pixels /= max(float(pixels.mean()), 1.)
    lap = float(ndimage.laplace(pixels).var())
    grad = float(np.mean((pixels[:, 2:] - pixels[:, :-2])**2) +
                 np.mean((pixels[2:] - pixels[:-2])**2)) if min(pixels.shape) >= 4 else 0.
    return lap, grad


@dataclass(frozen=True)
class Registration:
    reference_frame: int | None
    candidate: tuple[float, float] | None = None
    accepted: tuple[float, float] | None = None
    tile_support: int = 0
    residual_px: float | None = None
    confidence: str = "unknown"

    def row(self):
        row = asdict(self)
        for key in ("candidate", "accepted"):
            if row[key] is not None:
                row[key] = list(row[key])
        row["schema_version"] = 1
        row["raw_to_reference_xy"] = None
        if self.accepted is not None:
            dy, dx = self.accepted
            row["raw_to_reference_xy"] = [[1., 0., dx], [0., 1., dy]]
        return row


def _phase_peak(a, b):
    """Hann-windowed phase peak and integrated local response."""
    window = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])).astype(np.float32)
    cross = fft.rfft2(a * window) * fft.rfft2(b * window).conj()
    cross /= np.maximum(abs(cross), 1e-12)
    corr = fft.irfft2(cross, s=a.shape)
    peak = np.array(np.unravel_index(corr.argmax(), corr.shape))
    offsets = np.arange(-2, 3)
    patch = corr[np.ix_((peak[0] + offsets) % a.shape[0], (peak[1] + offsets) % a.shape[1])]
    response = float(patch.sum())
    shift = (peak + np.array(a.shape)//2) % a.shape - np.array(a.shape)//2
    if response > .1:
        shift = shift + np.array([offsets @ patch.sum(axis=1), offsets @ patch.sum(axis=0)]) / response
    return shift, response


def _global_fallback(a, b, scale, frame, rejected):
    fine, stride = thumbnail(a, 256)
    moving, _ = thumbnail(b, 256)
    if min(fine.shape) < 16:
        return rejected
    a, b = (im - ndimage.gaussian_filter(im, 3) for im in (fine, moving))
    scale *= stride
    shift, response = _phase_peak(a, b)
    candidate = tuple(float(v * scale) for v in shift)
    half_h, half_w = np.array(a.shape) // 2
    votes = []
    for y in (0, half_h):
        for x in (0, half_w):
            sl = np.s_[y:y + half_h, x:x + half_w]
            local, strength = _phase_peak(a[sl], b[sl])
            if strength >= .25 and np.linalg.norm(local - shift) * scale <= 6:
                votes.append(local)
    if response < .25 or len(votes) < 3:
        return rejected
    residual = float(np.median(np.linalg.norm(votes - shift, axis=1)) * scale)
    return Registration(frame, candidate, candidate, len(votes), residual, "low")


def register(reference, current, scale, frame, upsample=4):
    if reference.shape != current.shape or min(reference.shape) < 8:
        return Registration(frame)
    a, b = (im - ndimage.gaussian_filter(im, 3) for im in (reference, current))
    if not np.isfinite(a).all() or not np.isfinite(b).all() or min(a.std(), b.std()) < 1e-6:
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
    # Sparse fields can lose an entire quadrant to a departing cell. Two
    # independent, concordant tiles suffice only for a small translation.
    sparse = (len(residuals) == 2 and np.hypot(*candidate) <= 10
              and np.linalg.norm(residuals[0] - residuals[1]) * scale <= 1.5)
    if len(residuals) < 3 and not sparse:
        return _global_fallback(reference, current, scale, frame,
                                Registration(frame, candidate, tile_support=len(residuals)))
    median = np.median(residuals, axis=0)
    accepted = tuple(float(v * scale) for v in (np.array([iy, ix]) + median))
    residual = float(np.median(np.linalg.norm(residuals - median, axis=1)) * scale)
    confidence = "low" if len(residuals) < 4 or np.hypot(*accepted) > 30 else "high"
    return Registration(frame, candidate, accepted, len(residuals), residual, confidence)


class RegistrationTimeline:
    """Stream reference-relative translations and compose only supported steps."""

    def __init__(self, rows=None):
        self.rows = {} if rows is None else rows
        self.reference = None
        self.reference_frame = None
        self.to_origin = np.zeros(2)

    def observe(self, frame, image, focused):
        row = self.rows.get(frame)
        if row is None:
            if not focused:
                result = Registration(self.reference_frame)
            elif self.reference is None:
                result = Registration(frame, accepted=(0., 0.), confidence="origin")
            else:
                current, scale = thumbnail(image)
                result = register(self.reference, current, scale, self.reference_frame)
            row = self.rows[frame] = result.row()
        if row["accepted"] is not None and self.reference_frame != frame:
            self.reference, _ = thumbnail(image)
            self.reference_frame = frame
            self.to_origin += row["accepted"]
            row["raw_to_origin_yx"] = self.to_origin.tolist()
        return row
