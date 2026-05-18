"""
Training script: baseline model, adversarial training, gradient regularization.
Saves model checkpoints to artifacts/.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

# Add project root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.load_data import load_fraud_data, get_dataloaders, CREDIT_CARD_FRAUD_OPENML_ID
from src.model import FraudMLP, train_epoch, evaluate


def train_baseline(device, epochs=20, batch_size=256, lr=1e-3, save_path=None,
                  openml_id=CREDIT_CARD_FRAUD_OPENML_ID, balance_method="undersample", balance_ratio=5.0):
    out = load_fraud_data(
        use_synthetic=False, data_path="openml", openml_id=openml_id,
        balance_method=balance_method, balance_ratio=balance_ratio,
    )
    X_train, X_val, y_train, y_val, feature_names, feature_bounds, _, class_weight = out
    train_loader, val_loader = get_dataloaders(
        X_train, y_train, X_val, y_val, batch_size=batch_size
    )
    n_features = X_train.shape[1]
    model = FraudMLP(n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    if class_weight is not None:
        criterion = torch.nn.BCELoss(pos_weight=torch.tensor([class_weight], dtype=torch.float32, device=device))
    else:
        criterion = torch.nn.BCELoss()
    for ep in range(epochs):
        loss = train_epoch(model, train_loader, optimizer, criterion, device)
        acc = evaluate(model, val_loader, device)
        if (ep + 1) % 5 == 0:
            print(f"Epoch {ep+1}/{epochs} loss={loss:.4f} val_acc={acc:.4f}")
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state": model.state_dict(),
            "input_dim": n_features,
            "feature_bounds": feature_bounds,
            "feature_names": feature_names,
        }, save_path)
    return model, feature_bounds, feature_names


def adversarial_training_step(model, xb, yb, epsilon, feature_min, feature_max, device, pgd_steps=7):
    """Generate adversarial batch and add to loss. Uses more steps to align with evaluation PGD."""
    from src.attacks import pgd
    xb = xb.to(device)
    yb_np = yb.cpu().numpy()
    x_adv = pgd(model, xb, yb_np, epsilon=epsilon, steps=pgd_steps, step_size=epsilon / 2,
                feature_min=feature_min, feature_max=feature_max, device=device, targeted=False)
    x_adv = torch.from_numpy(x_adv).float().to(device)
    out_adv = model(x_adv).unsqueeze(1)
    yb_ = yb.to(device).float().unsqueeze(1)
    return torch.nn.functional.binary_cross_entropy(out_adv, yb_)


def train_epoch_adv(model, loader, optimizer, criterion, device, feature_min, feature_max, adv_eps=0.2, adv_weight=0.5, pgd_steps=7):
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device).float().unsqueeze(1)
        optimizer.zero_grad()
        out = model(xb).unsqueeze(1)
        loss_clean = criterion(out, yb)
        loss_adv = adversarial_training_step(model, xb, yb.squeeze(1), adv_eps, feature_min, feature_max, device, pgd_steps=pgd_steps)
        loss = (1 - adv_weight) * loss_clean + adv_weight * loss_adv
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def train_adversarial(device, epochs=20, batch_size=256, lr=1e-3, adv_eps=0.2, pgd_steps=7, save_path=None,
                      openml_id=CREDIT_CARD_FRAUD_OPENML_ID, balance_method="undersample", balance_ratio=5.0):
    out = load_fraud_data(
        use_synthetic=False, data_path="openml", openml_id=openml_id,
        balance_method=balance_method, balance_ratio=balance_ratio,
    )
    X_train, X_val, y_train, y_val, feature_names, feature_bounds, _, class_weight = out
    feature_min, feature_max = feature_bounds
    train_loader, val_loader = get_dataloaders(
        X_train, y_train, X_val, y_val, batch_size=batch_size
    )
    n_features = X_train.shape[1]
    model = FraudMLP(n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    if class_weight is not None:
        criterion = torch.nn.BCELoss(pos_weight=torch.tensor([class_weight], dtype=torch.float32, device=device))
    else:
        criterion = torch.nn.BCELoss()
    for ep in range(epochs):
        loss = train_epoch_adv(model, train_loader, optimizer, criterion, device, feature_min, feature_max, adv_eps=adv_eps, pgd_steps=pgd_steps)
        acc = evaluate(model, val_loader, device)
        if (ep + 1) % 5 == 0:
            print(f"Epoch {ep+1}/{epochs} adv_loss={loss:.4f} val_acc={acc:.4f}")
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state": model.state_dict(),
            "input_dim": n_features,
            "feature_bounds": feature_bounds,
            "feature_names": feature_names,
        }, save_path)
    return model, feature_bounds, feature_names


def gradient_penalty(model, x, device):
    """Input gradient norm for regularization: ||grad_x L||."""
    x = x.to(device).requires_grad_(True)
    out = model(x).mean()
    model.zero_grad()
    out.backward()
    return x.grad.norm(dim=1).mean()


def train_epoch_gradreg(model, loader, optimizer, criterion, device, lambda_gp=0.05):
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device).float().unsqueeze(1)
        optimizer.zero_grad()
        out = model(xb).unsqueeze(1)
        loss_ce = criterion(out, yb)
        gp = gradient_penalty(model, xb, device)
        loss = loss_ce + lambda_gp * gp
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def train_gradreg(device, epochs=20, batch_size=256, lr=1e-3, lambda_gp=0.05, save_path=None,
                 openml_id=CREDIT_CARD_FRAUD_OPENML_ID, balance_method="undersample", balance_ratio=5.0):
    out = load_fraud_data(
        use_synthetic=False, data_path="openml", openml_id=openml_id,
        balance_method=balance_method, balance_ratio=balance_ratio,
    )
    X_train, X_val, y_train, y_val, feature_names, feature_bounds, _, class_weight = out
    train_loader, val_loader = get_dataloaders(
        X_train, y_train, X_val, y_val, batch_size=batch_size
    )
    n_features = X_train.shape[1]
    model = FraudMLP(n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    if class_weight is not None:
        criterion = torch.nn.BCELoss(pos_weight=torch.tensor([class_weight], dtype=torch.float32, device=device))
    else:
        criterion = torch.nn.BCELoss()
    for ep in range(epochs):
        loss = train_epoch_gradreg(model, train_loader, optimizer, criterion, device, lambda_gp=lambda_gp)
        acc = evaluate(model, val_loader, device)
        if (ep + 1) % 5 == 0:
            print(f"Epoch {ep+1}/{epochs} loss={loss:.4f} val_acc={acc:.4f}")
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state": model.state_dict(),
            "input_dim": n_features,
            "feature_bounds": feature_bounds,
            "feature_names": feature_names,
        }, save_path)
    return model, feature_bounds, feature_names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "adversarial", "gradreg"], default="baseline")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--save", default=None, help="Path to save checkpoint")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    artifacts = ROOT / "artifacts"
    save_path = args.save or str(artifacts / f"fraud_mlp_{args.mode}.pt")
    if args.mode == "baseline":
        train_baseline(device, epochs=args.epochs, save_path=save_path)
    elif args.mode == "adversarial":
        train_adversarial(device, epochs=args.epochs, save_path=save_path)
    else:
        train_gradreg(device, epochs=args.epochs, save_path=save_path)
    print(f"Saved to {save_path}")


if __name__ == "__main__":
    main()
