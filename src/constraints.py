"""
Constraint projection for adversarial examples.
Enforces feature bounds and optional immutable (non-modifiable) features.
"""
import numpy as np
import torch


def project_to_bounds(x, feature_min, feature_max, immutable_mask=None):
    """
    Project x into [feature_min, feature_max]. Optionally keep immutable_mask indices unchanged.
    x: (N, D) array or tensor
    feature_min, feature_max: (D,) or (1, D)
    immutable_mask: (D,) bool; True = do not perturb (keep original values from x_orig if provided).
    """
    if isinstance(x, np.ndarray):
        x = np.clip(x, feature_min, feature_max)
        if immutable_mask is not None:
            # Caller must pass original x for immutable positions if needed
            pass
        return x
    x = torch.clamp(x, feature_min, feature_max)
    return x


def project_perturbation(x_clean, delta, feature_min, feature_max, immutable_mask=None):
    """
    x_adv = clip(x_clean + delta, feature_min, feature_max).
    If immutable_mask is set, zero out delta on those dimensions so they stay at x_clean.
    """
    if immutable_mask is not None:
        if isinstance(delta, torch.Tensor):
            delta = delta.clone()
            delta[..., immutable_mask] = 0
        else:
            delta = np.copy(delta)
            delta[..., immutable_mask] = 0
    x_adv = x_clean + delta
    return project_to_bounds(x_adv, feature_min, feature_max, immutable_mask)
