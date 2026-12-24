"""
MRI corruptions used for the robustness study.

All corruptions act on RAW (un-normalised) 2D slices of shape (C, H, W), before
normalisation and filtering, so the pipeline sees them the way it would see a
low-quality scan.

  noise   - Rician noise (magnitude of complex Gaussian), the physical MRI noise model.
            Seen during training when noise augmentation is on.
  bias    - smooth multiplicative intensity non-uniformity (bias field). UNSEEN in training.
  motion  - k-space ghosting: periodic k-space lines attenuated, which produces
            ghost copies along the phase-encoding axis. UNSEEN in training.

Severity 1..3. Severity 0 = clean.
"""
import numpy as np

CORRUPTIONS = ["clean", "noise", "bias", "motion"]
SEVERITIES = (1, 2, 3)

# Noise sigma as a fraction of the 99th-percentile brain intensity.
NOISE_LEVELS = {1: 0.03, 2: 0.06, 3: 0.10}
# Peak-to-peak strength of log bias field.
BIAS_LEVELS = {1: 0.3, 2: 0.6, 3: 0.9}
# (every n-th k-space line, attenuation)
MOTION_LEVELS = {1: (8, 0.4), 2: (6, 0.6), 3: (4, 0.8)}


def _ref_intensity(ch, mask):
    vals = ch[mask] if mask is not None and mask.any() else ch[ch > 0]
    if vals.size == 0:
        return 1.0
    return float(np.percentile(vals, 99)) + 1e-6


def rician_noise(img, sigma_frac, rng, mask=None):
    out = np.empty_like(img)
    for c in range(img.shape[0]):
        sigma = sigma_frac * _ref_intensity(img[c], mask)
        n1 = rng.normal(0.0, sigma, img[c].shape)
        n2 = rng.normal(0.0, sigma, img[c].shape)
        out[c] = np.sqrt((img[c] + n1) ** 2 + n2 ** 2)
    return out.astype(np.float32)


def bias_field(img, strength, rng):
    _, h, w = img.shape
    y, x = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    # random 3rd-order polynomial, same field for all modalities (same coil)
    terms = [x, y, x * y, x ** 2, y ** 2, x ** 3, y ** 3, x ** 2 * y, x * y ** 2]
    coef = rng.uniform(-1, 1, len(terms))
    field = sum(c * t for c, t in zip(coef, terms))
    field = field - field.mean()
    rng_ = field.max() - field.min()
    if rng_ > 1e-8:
        field = field / rng_ * strength
    return (img * np.exp(field)[None]).astype(np.float32)


def motion_ghosting(img, every_n, attenuation, rng):
    out = np.empty_like(img)
    axis = int(rng.integers(0, 2))  # phase-encoding direction
    for c in range(img.shape[0]):
        k = np.fft.fftshift(np.fft.fft2(img[c]))
        n = k.shape[axis]
        start = int(rng.integers(0, every_n))
        lines = np.arange(start, n, every_n)
        centre = n // 2
        lines = lines[np.abs(lines - centre) > 2]  # keep the k-space centre (contrast)
        if axis == 0:
            k[lines, :] *= (1.0 - attenuation)
        else:
            k[:, lines] *= (1.0 - attenuation)
        out[c] = np.abs(np.fft.ifft2(np.fft.ifftshift(k)))
    return out.astype(np.float32)


def apply_corruption(img, kind, severity, rng, mask=None):
    """img: (C,H,W) raw float32. Returns corrupted copy."""
    if kind == "clean" or severity == 0:
        return img.copy()
    if kind == "noise":
        return rician_noise(img, NOISE_LEVELS[severity], rng, mask)
    if kind == "bias":
        return bias_field(img, BIAS_LEVELS[severity], rng)
    if kind == "motion":
        n, a = MOTION_LEVELS[severity]
        return motion_ghosting(img, n, a, rng)
    raise ValueError(f"unknown corruption {kind}")


def random_noise_augment(img, rng, mask=None, p=0.5, max_sigma=0.08):
    """Training-time noise augmentation: Rician noise with random sigma."""
    if rng.random() >= p:
        return img
    return rician_noise(img, float(rng.uniform(0.005, max_sigma)), rng, mask)
