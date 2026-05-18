"""
Adversarial example detector: binary classifier (clean vs adversarial).
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


def extract_detector_features(model, x, device, y_true=None):
    """
    For each sample, compute: (pred_prob, gradient_norm).
    Returns (N, 2) numpy array.
    """
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x.astype(np.float32)).to(device)
    x = x.requires_grad_(True)
    model.eval()
    out = model(x).squeeze()
    if out.dim() == 0:
        out = out.unsqueeze(0)
    if y_true is None:
        y_true = (out.detach() >= 0.5).float()
    else:
        y_true = torch.as_tensor(y_true, dtype=torch.float32, device=x.device)
        if np.isscalar(y_true) or (hasattr(y_true, "shape") and y_true.ndim == 0):
            y_true = torch.full_like(out, float(y_true))
        elif y_true.dim() == 0:
            y_true = y_true.unsqueeze(0)
    loss = nn.functional.binary_cross_entropy(out, y_true, reduction="sum")
    model.zero_grad()
    loss.backward()
    grad_norms = torch.norm(x.grad, dim=1).detach().cpu().numpy()
    pred_prob = out.detach().cpu().numpy()
    if pred_prob.ndim == 0:
        pred_prob = np.array([pred_prob])
    if np.isscalar(grad_norms):
        grad_norms = np.array([grad_norms])
    features = np.stack([pred_prob, grad_norms], axis=1)
    return features


def train_detector(model, X_clean, X_adv, device, use_sklearn=True):
    """
    Build detector: 0 = clean, 1 = adversarial.
    use_sklearn=True: use RandomForest on (pred_prob, grad_norm) features.
    """
    f_clean = extract_detector_features(model, X_clean, device, y_true=None)
    # For adversarial samples we use y=1 (fraud) for gradient
    f_adv = extract_detector_features(model, X_adv, device, y_true=1)
    X_det = np.vstack([f_clean, f_adv])
    y_det = np.array([0] * len(f_clean) + [1] * len(f_adv))
    scaler = StandardScaler()
    X_det = scaler.fit_transform(X_det)
    if use_sklearn:
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X_det, y_det)
        return clf, scaler
    return None, scaler


def predict_detector(detector, scaler, model, x, device):
    """Return probability of adversarial (1) for each sample."""
    f = extract_detector_features(model, x, device)
    f = scaler.transform(f)
    if hasattr(detector, "predict_proba"):
        return detector.predict_proba(f)[:, 1]
    return np.zeros(len(f))


def save_detector(detector, scaler, path):
    import joblib
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"detector": detector, "scaler": scaler}, path)


def load_detector(path):
    import joblib
    data = joblib.load(path)
    return data["detector"], data["scaler"]
