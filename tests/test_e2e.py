"""
End-to-end test: OpenML data -> train baseline -> run attacks -> run experiment.
Requires network for OpenML fetch. Run from project root:
  python tests/test_e2e.py
  or: pytest tests/test_e2e.py -v
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Use project-local cache for OpenML/sklearn data (avoids permission issues)
_cache = ROOT / "artifacts" / "openml_cache"
_cache.mkdir(parents=True, exist_ok=True)
os.environ["SCIKIT_LEARN_DATA"] = str(_cache)

import numpy as np
import torch


def test_load_openml_data():
    """Load fraud data from OpenML (Credit Card Fraud 42175) with undersampling."""
    from data.load_data import load_fraud_data, CREDIT_CARD_FRAUD_OPENML_ID

    X_train, X_val, y_train, y_val, feature_names, feature_bounds, scaler, _ = load_fraud_data(
        use_synthetic=False, data_path="openml", openml_id=CREDIT_CARD_FRAUD_OPENML_ID,
        random_state=42, balance_method="undersample", balance_ratio=5.0,
    )
    assert X_train.ndim == 2 and X_val.ndim == 2
    assert len(feature_names) == X_train.shape[1]
    assert X_train.shape[0] == y_train.shape[0] and X_val.shape[0] == y_val.shape[0]
    assert set(np.unique(y_train)) <= {0, 1} and set(np.unique(y_val)) <= {0, 1}
    feature_min, feature_max = feature_bounds
    assert feature_min.shape[0] == X_train.shape[1] and feature_max.shape[0] == X_train.shape[1]
    return X_train, X_val, y_train, y_val, feature_bounds, feature_names


def test_train_baseline(X_train, X_val, y_train, y_val, feature_bounds, feature_names):
    """Train baseline MLP for 2 epochs and save."""
    from data.load_data import get_dataloaders
    from src.model import FraudMLP, train_epoch, evaluate

    device = torch.device("cpu")
    train_loader, val_loader = get_dataloaders(
        X_train, y_train, X_val, y_val, batch_size=256
    )
    model = FraudMLP(X_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.BCELoss()

    for ep in range(2):
        train_epoch(model, train_loader, optimizer, criterion, device)
    acc = evaluate(model, val_loader, device)
    assert 0 <= acc <= 1

    save_path = ROOT / "artifacts" / "test_baseline.pt"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "input_dim": X_train.shape[1],
        "feature_bounds": feature_bounds,
        "feature_names": feature_names,
    }, save_path)
    return save_path, model, feature_bounds


def test_attacks(model, X_val, y_val, feature_bounds, device):
    """Run FGSM and PGD on a few fraud samples."""
    from src.attacks import fgsm, pgd

    fraud_idx = np.where(y_val == 1)[0]
    if len(fraud_idx) == 0:
        fraud_idx = np.arange(min(5, len(y_val)))
    n_test = min(5, len(fraud_idx))
    idx = fraud_idx[:n_test]
    X_fraud = X_val[idx]
    y_fraud = y_val[idx]
    feature_min, feature_max = feature_bounds
    eps = 0.1

    x_adv_fgsm = fgsm(model, X_fraud, y_fraud, eps, feature_min, feature_max, device)
    assert x_adv_fgsm.shape == X_fraud.shape
    assert np.isfinite(x_adv_fgsm).all()

    x_adv_pgd = pgd(
        model, X_fraud, y_fraud, epsilon=eps, steps=3, step_size=eps / 2,
        feature_min=feature_min, feature_max=feature_max, device=device,
    )
    assert x_adv_pgd.shape == X_fraud.shape
    assert np.isfinite(x_adv_pgd).all()

    prob_before = model.predict_proba(X_fraud)
    prob_after_fgsm = model.predict_proba(x_adv_fgsm)
    prob_after_pgd = model.predict_proba(x_adv_pgd)
    assert prob_before.shape == (n_test,) and prob_after_fgsm.shape == (n_test,)
    assert np.all(np.isfinite(prob_before)) and np.all(np.isfinite(prob_after_fgsm))


def test_experiment(model, X_val, y_val, feature_bounds, device):
    """Run experiment (small epsilon sweep) and check result structure."""
    from src.experiment import run_experiment

    epsilons = [0.05, 0.1, 0.2]
    res = run_experiment(
        model, X_val, y_val, feature_bounds, device,
        epsilons=epsilons, attack_method="fgsm",
    )
    assert "epsilons" in res and "asr" in res and "recall" in res
    assert len(res["epsilons"]) == len(epsilons)
    assert all(0 <= v <= 1 for v in res["asr"])
    assert all(0 <= v <= 1 for v in res["recall"])
    assert len(res["l2"]) == len(epsilons) and len(res["linf"]) == len(epsilons)


def test_detector(model, X_val, y_val, feature_bounds, device):
    """Train adversarial detector and predict."""
    from src.attacks import pgd
    from src.detector import train_detector, predict_detector, save_detector, load_detector

    fraud_idx = np.where(y_val == 1)[0]
    if len(fraud_idx) < 10:
        return
    X_fraud = X_val[fraud_idx[:50]]
    y_fraud = y_val[fraud_idx[:50]]
    feature_min, feature_max = feature_bounds
    x_adv = pgd(
        model, X_fraud, y_fraud, epsilon=0.2, steps=3, step_size=0.1,
        feature_min=feature_min, feature_max=feature_max, device=device,
    )
    detector, scaler = train_detector(model, X_fraud, x_adv, device)
    scores = predict_detector(detector, scaler, model, x_adv[:5], device)
    assert scores.shape == (5,) and np.isfinite(scores).all() and (scores >= 0).all() and (scores <= 1).all()

    det_path = ROOT / "artifacts" / "test_detector.joblib"
    save_detector(detector, scaler, str(det_path))
    assert det_path.exists()
    d2, s2 = load_detector(str(det_path))
    scores2 = predict_detector(d2, s2, model, x_adv[:5], device)
    np.testing.assert_allclose(scores, scores2, rtol=1e-5)


def run_e2e():
    """Run all e2e steps and print progress."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Step 1: Load OpenML data (42477 - default of credit card clients)...")
    X_train, X_val, y_train, y_val, feature_bounds, feature_names = test_load_openml_data()
    print(f"  Train {X_train.shape[0]}, Val {X_val.shape[0]}, features {len(feature_names)}")

    print("Step 2: Train baseline (2 epochs)...")
    save_path, model, feature_bounds = test_train_baseline(
        X_train, X_val, y_train, y_val, feature_bounds, feature_names
    )
    print(f"  Saved to {save_path}")

    print("Step 3: Run FGSM and PGD...")
    test_attacks(model, X_val, y_val, feature_bounds, device)
    print("  OK")

    print("Step 4: Run experiment (ASR/Recall vs epsilon)...")
    test_experiment(model, X_val, y_val, feature_bounds, device)
    print("  OK")

    print("Step 5: Train and use adversarial detector...")
    test_detector(model, X_val, y_val, feature_bounds, device)
    print("  OK")

    print("All e2e tests passed.")


if __name__ == "__main__":
    run_e2e()
