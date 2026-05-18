"""
White-box adversarial attack engine: FGSM and PGD.
Uses gradient of BCE loss w.r.t. input; enforces L_inf/L2 bounds and feature projection.
"""
import numpy as np
import torch


def _ensure_tensor(x, device):
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x.astype(np.float32)).to(device)
    x = x.requires_grad_(True)
    return x


def compute_input_gradient(model, x, y_true, device, create_graph=False):
    """
    Gradient of BCE loss w.r.t. input x.
    x: (N, D), y_true: (N,) binary 0/1.
    Returns grad (N, D).
    """
    model.eval()
    x = _ensure_tensor(x, device)
    out = model(x).squeeze()
    if out.dim() == 0:
        out = out.unsqueeze(0)
    y = torch.as_tensor(y_true, dtype=torch.float32, device=x.device)
    if y.dim() == 0:
        y = y.unsqueeze(0)
    bce = torch.nn.functional.binary_cross_entropy(out, y, reduction="mean")
    model.zero_grad()
    bce.backward(create_graph=create_graph)
    return x.grad.detach()


def fgsm(model, x, y_true, epsilon, feature_min, feature_max, device, immutable_mask=None, targeted=True):
    """
    FGSM: x_adv = x +/- eps * sign(grad_x L).
    targeted=True  (default): evasion — target class 0, minimise BCE(out,0) → decrease P(fraud).
    targeted=False: untargeted — maximise BCE(out, y_true) → worst-case perturbation for any class.
    """
    if isinstance(x, np.ndarray):
        x_t = torch.from_numpy(x.astype(np.float32)).to(device)
    else:
        x_t = x.to(device)
    if targeted:
        y_attack = torch.zeros_like(torch.as_tensor(y_true, dtype=torch.float32))
        grad = compute_input_gradient(model, x_t, y_attack, device)
        delta = -epsilon * torch.sign(grad)
    else:
        grad = compute_input_gradient(model, x_t, y_true, device)
        delta = epsilon * torch.sign(grad)
    if immutable_mask is not None:
        delta[:, immutable_mask] = 0
    x_adv = x_t + delta
    fmin = torch.as_tensor(feature_min, dtype=torch.float32, device=device)
    fmax = torch.as_tensor(feature_max, dtype=torch.float32, device=device)
    if fmin.dim() == 1:
        fmin = fmin.unsqueeze(0)
    if fmax.dim() == 1:
        fmax = fmax.unsqueeze(0)
    x_adv = torch.clamp(x_adv, fmin, fmax)
    return x_adv.detach().cpu().numpy()


def pgd(model, x, y_true, epsilon, steps, step_size, feature_min, feature_max, device, immutable_mask=None, targeted=True):
    """
    PGD: iterative FGSM with projection each step.
    targeted=True  (default): evasion — target class 0, minimise BCE(out,0).
    targeted=False: untargeted — maximise BCE(out, y_true) for adversarial training.
    """
    if isinstance(x, np.ndarray):
        x_orig = torch.from_numpy(x.astype(np.float32)).to(device)
    else:
        x_orig = x.to(device)
    x_adv = x_orig.clone().detach()
    feature_min = torch.as_tensor(feature_min, dtype=torch.float32, device=device)
    feature_max = torch.as_tensor(feature_max, dtype=torch.float32, device=device)
    if feature_min.dim() == 1:
        feature_min = feature_min.unsqueeze(0)
    if feature_max.dim() == 1:
        feature_max = feature_max.unsqueeze(0)

    for _ in range(steps):
        x_adv = x_adv.requires_grad_(True)
        if targeted:
            y_attack = torch.zeros_like(torch.as_tensor(y_true, dtype=torch.float32))
            grad = compute_input_gradient(model, x_adv, y_attack, device)
            delta = -step_size * torch.sign(grad)
        else:
            grad = compute_input_gradient(model, x_adv, y_true, device)
            delta = step_size * torch.sign(grad)
        if immutable_mask is not None:
            delta[:, immutable_mask] = 0
        x_adv = (x_adv + delta).detach()
        x_adv = torch.clamp(x_adv, feature_min, feature_max)
        delta_total = x_adv - x_orig
        delta_total = torch.clamp(delta_total, -epsilon, epsilon)
        x_adv = (x_orig + delta_total).clamp(feature_min, feature_max)
    return x_adv.detach().cpu().numpy()
