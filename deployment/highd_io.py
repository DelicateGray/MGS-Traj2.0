"""NumPy input and output contract shared by validation and the CPU package."""
import numpy as np


def parameters(stats):
    """The six training-history Z-score parameters, never fitted on evaluation data."""
    mean, std = [
        np.asarray([stats[f"{part}_{key}"] for part in ("pos", "vel", "acc")],
                   dtype=np.float32).reshape(6) for key in ("mean", "std")
    ]
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()):
        raise ValueError("Invalid normalization statistics")
    return mean, std


def normalize(raw, mask, stats):
    """raw [B, 11, 15, 6] already uses the current target center as origin."""
    raw, mask = np.asarray(raw, dtype=np.float32), np.asarray(mask)
    if raw.shape[1:] != (11, 15, 6) or raw.shape[:-1] != mask.shape or mask.dtype != bool:
        raise ValueError("Expected [B,11,15,6] highD history and Boolean mask")
    if mask[:, 0].any() or not np.isfinite(raw[~mask]).all() or np.any(raw[:, 0, -1, :2]):
        raise ValueError("Incomplete or incorrectly centered highD history")
    mean, std = parameters(stats)
    normalized = (raw - mean) / std
    normalized[mask] = 0
    return normalized


def relative_xy(z, stats):
    """Decode direct target positions. No cumulative sum or legacy shift."""
    mean, std = parameters(stats)
    return np.asarray(z, dtype=np.float64) * std[:2] + mean[:2]


def resample_50ms(relative, step_ms):
    """Interpolate positions from a zero anchor at t=0. Return +50 ms ... +5 s."""
    points = np.asarray(relative, dtype=np.float64)
    if step_ms not in (40, 200) or points.shape[1:] != (5000 // step_ms, 2):
        raise ValueError("Expected [B,125,2] at 25 Hz or [B,25,2] at 5 Hz")
    anchor = np.zeros((len(points), 1, 2))
    points = np.concatenate((anchor, points), axis=1)
    left, remainder = np.divmod(np.arange(50, 5001, 50), step_ms)
    right = left + (remainder != 0)
    weight = (remainder / step_ms)[:, None]
    return points[:, left] * (1. - weight) + points[:, right] * weight
