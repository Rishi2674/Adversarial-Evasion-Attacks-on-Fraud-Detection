"""
Baseline MLP fraud detection model.
Binary cross-entropy loss; output is probability of fraud (class 1).
"""
import numpy as np
import torch
import torch.nn as nn


class FraudMLP(nn.Module):
    """MLP for binary fraud classification. Input: raw feature vector; Output: P(fraud)."""

    def __init__(self, input_dim, hidden_dims=(64, 32), dropout=0.2):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(prev, 1)

    def forward(self, x):
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x.astype(np.float32))
        if x.dim() == 1:
            x = x.unsqueeze(0)
        h = self.backbone(x)
        logit = self.head(h)
        return torch.sigmoid(logit).squeeze(-1)

    def predict_proba(self, x):
        return self.forward(x).detach().cpu().numpy()

    def predict(self, x, threshold=0.5):
        p = self.predict_proba(x)
        return (p >= threshold).astype(np.int64)


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device).float().unsqueeze(1)
        optimizer.zero_grad()
        out = model(xb).unsqueeze(1)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = (model(xb) >= 0.5).long()
            correct += (pred == yb).sum().item()
            total += yb.size(0)
    return correct / total if total else 0.0
