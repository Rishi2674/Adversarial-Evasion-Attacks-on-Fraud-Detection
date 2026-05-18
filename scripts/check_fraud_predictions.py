"""
Report fraud vs legit counts in the dataset and how the validation set
(used in the dashboard) is predicted by each trained model.

Run from project root:
  python scripts/check_fraud_predictions.py

Uses the same data loading as the dashboard (OpenML 42175, same balance_method).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.load_data import (
    load_fraud_data,
    _load_openml_fraud,
    CREDIT_CARD_FRAUD_OPENML_ID,
)


def main():
    random_state = 42
    # Match dashboard: same openml_id and balance_method so validation set is identical
    openml_id = CREDIT_CARD_FRAUD_OPENML_ID
    balance_method = None  # change if your app uses undersample/smote

    print("=" * 60)
    print("1. DATASET INITIALLY (full data before split)")
    print("=" * 60)
    df = _load_openml_fraud(openml_id=openml_id, random_state=random_state)
    y_full = df["Class"].values.astype(np.int64)
    n_total = len(y_full)
    n_fraud_full = int((y_full == 1).sum())
    n_legit_full = int((y_full == 0).sum())
    print(f"   Total samples:     {n_total:,}")
    print(f"   Fraud (Class=1):  {n_fraud_full:,}  ({100 * n_fraud_full / n_total:.2f}%)")
    print(f"   Legit (Class=0):  {n_legit_full:,}  ({100 * n_legit_full / n_total:.2f}%)")

    print()
    print("=" * 60)
    print("2. VALIDATION SET (used in dashboard, 20% stratified split)")
    print("=" * 60)
    X_train, X_val, y_train, y_val, feature_names, feature_bounds, scaler, _ = load_fraud_data(
        use_synthetic=False,
        data_path="openml",
        openml_id=openml_id,
        random_state=random_state,
        balance_method=balance_method,
    )
    n_val = len(y_val)
    n_fraud_val = int((y_val == 1).sum())
    n_legit_val = int((y_val == 0).sum())
    print(f"   Validation size:   {n_val:,}")
    print(f"   True fraud:        {n_fraud_val:,}  ({100 * n_fraud_val / n_val:.2f}%)")
    print(f"   True legit:        {n_legit_val:,}  ({100 * n_legit_val / n_val:.2f}%)")

    print()
    print("=" * 60)
    print("3. MODEL PREDICTIONS ON VALIDATION SET")
    print("=" * 60)
    device = __import__("torch").device("cuda" if __import__("torch").cuda.is_available() else "cpu")
    artifacts = ROOT / "artifacts"
    from src.experiment import load_model

    for name, fname in [
        ("baseline", "fraud_mlp_baseline.pt"),
        ("adversarial", "fraud_mlp_adversarial.pt"),
        ("gradreg", "fraud_mlp_gradreg.pt"),
    ]:
        path = artifacts / fname
        if not path.exists():
            print(f"   [{name}] checkpoint not found, skip.")
            continue
        model, _, _ = load_model(str(path), device)
        prob = model.predict_proba(X_val)
        pred = (prob >= 0.5).astype(np.int64)
        n_pred_fraud = int((pred == 1).sum())
        n_pred_legit = int((pred == 0).sum())
        print(f"\n   --- {name} ---")
        print(f"   Predicted as legitimate: {n_pred_legit:,}  ({100 * n_pred_legit / n_val:.2f}%)")
        print(f"   Predicted as fraud:     {n_pred_fraud:,}  ({100 * n_pred_fraud / n_val:.2f}%)")
        # Confusion by true label
        true_fraud_idx = y_val == 1
        true_legit_idx = y_val == 0
        fraud_pred_legit = np.sum(true_fraud_idx & (pred == 0))
        fraud_pred_fraud = np.sum(true_fraud_idx & (pred == 1))
        legit_pred_legit = np.sum(true_legit_idx & (pred == 0))
        legit_pred_fraud = np.sum(true_legit_idx & (pred == 1))
        print(f"   (Of true fraud:  {fraud_pred_fraud} predicted fraud,  {fraud_pred_legit} predicted legit)")
        print(f"   (Of true legit:  {legit_pred_legit} predicted legit,  {legit_pred_fraud} predicted fraud)")

    print()
    print("=" * 60)


if __name__ == "__main__":
    main()
