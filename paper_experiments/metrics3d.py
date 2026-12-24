"""
3D per-patient metrics. HD95 here is the real 95th-percentile symmetric surface
distance in millimetres (the project's original 'HD95' was the full Hausdorff
distance, which is the 100th percentile and very sensitive to single outliers).
"""
import numpy as np
from scipy import ndimage


def _surface(m):
    if not m.any():
        return m
    return m & ~ndimage.binary_erosion(m, structure=np.ones((3, 3, 3)), border_value=0)


def hd95(pred, gt, spacing):
    pred, gt = pred.astype(bool), gt.astype(bool)
    if not gt.any() and not pred.any():
        return 0.0
    if not gt.any() or not pred.any():
        # BraTS convention: worst case = image diagonal (373.13 mm at full resolution)
        return float(np.sqrt(sum((s * n) ** 2 for s, n in zip(spacing, gt.shape))))
    sp, sg = _surface(pred), _surface(gt)
    dt_g = ndimage.distance_transform_edt(~sg, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    d = np.concatenate([dt_g[sp], dt_p[sg]])
    return float(np.percentile(d, 95))


def all_metrics(pred, gt, spacing):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    eps = 1e-8
    if gt.sum() + pred.sum() == 0:
        dice = 1.0
    else:
        dice = 2 * tp / (2 * tp + fp + fn + eps)
    return {
        "dice": float(dice),
        "iou": float(tp / (tp + fp + fn + eps)) if (tp + fp + fn) else 1.0,
        "sensitivity": float(tp / (tp + fn + eps)) if (tp + fn) else 1.0,
        "precision": float(tp / (tp + fp + eps)) if (tp + fp) else 1.0,
        "hd95": hd95(pred, gt, spacing),
    }
