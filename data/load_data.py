"""
Data loading and preprocessing for fraud detection.
Uses a publicly available-style dataset: synthetic imbalanced binary data
(reproducible, no external download). Optional OpenML loader for real fraud data.
Supports Credit Card Fraud (OpenML 42175) with balancing: undersample, SMOTE, or class weights.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# OpenML dataset ID for Credit Card Fraud Detection (492 frauds / 284,807 transactions)
# CREDIT_CARD_FRAUD_OPENML_ID = 42175
CREDIT_CARD_FRAUD_OPENML_ID = 42477

# Default feature bounds for constraint projection (min, max per column)
FEATURE_COLUMN_PREFIX = "F"

# Max pos_weight for BCE to avoid numerical issues
MAX_POS_WEIGHT = 500.0


def get_synthetic_fraud_data(n_samples=50_000, n_features=30, fraud_ratio=0.002, random_state=42):
    """
    Generate a synthetic fraud-like dataset (imbalanced binary classification).
    Reproducible and requires no external download.
    """
    n_fraud = max(1, int(n_samples * fraud_ratio))
    n_legit = n_samples - n_fraud
    weights = [1 - fraud_ratio, fraud_ratio]
    X, y = np.zeros((n_samples, n_features)), np.zeros(n_samples, dtype=np.int64)
    np.random.seed(random_state)
    # Fraud class
    X[:n_fraud] = np.random.RandomState(random_state + 1).randn(n_fraud, n_features) * 1.5 + 0.5
    y[:n_fraud] = 1
    # Legit class
    X[n_fraud:] = np.random.RandomState(random_state + 2).randn(n_legit, n_features) * 0.5
    y[n_fraud:] = 0
    columns = [f"{FEATURE_COLUMN_PREFIX}{i}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=columns)
    df["Class"] = y
    return df


def _load_openml_fraud(openml_id=42477, random_state=42):
    """Load binary classification dataset from OpenML. Returns DataFrame with 'Class' column (0/1)."""
    from sklearn.datasets import fetch_openml
    data = fetch_openml(data_id=openml_id, as_frame=True, parser="auto")
    df = data.frame.copy()
    if "Class" in df.columns:
        pass
    elif "y" in df.columns:
        df["Class"] = (pd.to_numeric(df["y"], errors="coerce") > 0.5).astype(np.int64)
        df = df.drop(columns=["y"])
    elif "class" in df.columns:
        c = df["class"]
        df["Class"] = (c.astype(str).str.lower().isin(("1", "true", "yes")) | (pd.to_numeric(c, errors="coerce") > 0.5)).astype(np.int64)
        df = df.drop(columns=["class"])
    elif "default.payment.next.month" in df.columns:
        df["Class"] = (pd.to_numeric(df["default.payment.next.month"], errors="coerce") > 0.5).astype(np.int64)
        df = df.drop(columns=["default.payment.next.month"])
    else:
        # Use last column as target if binary, or find a binary column
        last = df.columns[-1]
        if df[last].nunique() <= 10:
            df["Class"] = (pd.to_numeric(df[last], errors="coerce") > 0.5).astype(np.int64)
            df = df.drop(columns=[last])
        else:
            for col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() <= 10:
                    df["Class"] = (pd.to_numeric(df[col], errors="coerce") > 0.5).astype(np.int64)
                    df = df.drop(columns=[col])
                    break
            else:
                raise ValueError("Could not find binary target in OpenML dataset.")
    feature_cols = [c for c in df.columns if c != "Class"]
    for c in feature_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(axis=1, how="all")
    if "Class" not in df.columns:
        raise ValueError("OpenML dataset: no 'Class' target after cleaning.")
    feature_cols = [c for c in df.columns if c != "Class"]
    df = df[feature_cols + ["Class"]].dropna()
    return df


def _balance_train(X_train, y_train, balance_method, balance_ratio, random_state, fraud_label=1):
    """
    Balance the training set only. Validation set is left unchanged for realistic evaluation.
    - undersample: keep all frauds, randomly sample legit to at most balance_ratio * n_fraud.
    - smote: undersample legit then SMOTE fraud to balance.
    - class_weight / None: no resampling.
    Returns (X_train_bal, y_train_bal).
    """
    n_fraud = int((y_train == fraud_label).sum())
    n_legit = int((y_train != fraud_label).sum())
    if n_fraud == 0 or balance_method is None or balance_method == "class_weight":
        return X_train, y_train

    if balance_method == "undersample":
        n_legit_target = min(n_legit, max(n_fraud, int(balance_ratio * n_fraud)))
        rng = np.random.RandomState(random_state)
        idx_legit = np.where(y_train != fraud_label)[0]
        idx_fraud = np.where(y_train == fraud_label)[0]
        if n_legit_target < len(idx_legit):
            idx_legit_sel = rng.choice(idx_legit, size=n_legit_target, replace=False)
        else:
            idx_legit_sel = idx_legit
        idx_keep = np.concatenate([idx_fraud, idx_legit_sel])
        rng.shuffle(idx_keep)
        return X_train[idx_keep], y_train[idx_keep]

    if balance_method == "smote":
        try:
            from imblearn.over_sampling import SMOTE
            from imblearn.under_sampling import RandomUnderSampler
            from imblearn.pipeline import Pipeline
        except ImportError:
            raise ImportError("SMOTE requires imbalanced-learn: pip install imbalanced-learn")
        n_legit_max = min(n_legit, int(balance_ratio * n_fraud) * 2)
        under = RandomUnderSampler(
            sampling_strategy={0: n_legit_max, 1: n_fraud},
            random_state=random_state,
        )
        k_neighbors = min(5, n_fraud - 1)
        if k_neighbors < 1:
            return X_train, y_train
        over = SMOTE(
            sampling_strategy={0: n_legit_max, 1: n_legit_max},
            k_neighbors=k_neighbors,
            random_state=random_state,
        )
        pipeline = Pipeline([("under", under), ("over", over)])
        X_bal, y_bal = pipeline.fit_resample(X_train, y_train)
        return X_bal, y_bal

    return X_train, y_train


def load_fraud_data(use_synthetic=True, data_path=None, openml_id=CREDIT_CARD_FRAUD_OPENML_ID, random_state=42,
                    balance_method="undersample", balance_ratio=5.0):
    """
    Load fraud dataset. Returns (X_train, X_val, y_train, y_val, feature_names, feature_bounds, scaler, class_weight).

    - use_synthetic=True, data_path=None: synthetic data.
    - data_path='openml': load from OpenML (openml_id). Default 42175 = Credit Card Fraud Detection.
    - data_path=<path>: load from CSV.

    Balancing (training set only; validation kept original for realistic metrics):
    - balance_method='undersample': keep all frauds, sample legit to balance_ratio * n_fraud (default 5).
    - balance_method='smote': undersample then SMOTE to balance.
    - balance_method='class_weight': no resample; return pos_weight for BCE (capped).
    - balance_method=None: no balancing.
    """
    if use_synthetic and data_path is None:
        df = get_synthetic_fraud_data(random_state=random_state)
    elif data_path == "openml":
        df = _load_openml_fraud(openml_id=openml_id, random_state=random_state)
    else:
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"Data path not found: {data_path}")
        df = pd.read_csv(path)
        if "Class" not in df.columns and "class" in df.columns:
            df["Class"] = (df["class"].astype(str).str.lower() == "1").astype(np.int64)

    feature_cols = [c for c in df.columns if c != "Class"]
    X = df[feature_cols].astype(np.float64).values
    y = df["Class"].values.astype(np.int64)

    # Train/val split (stratified)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    # Balance training set only (validation stays imbalanced for realistic evaluation)
    X_train, y_train = _balance_train(
        X_train, y_train, balance_method, balance_ratio, random_state
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    # Feature bounds from training data (for projection)
    feature_min = X_train.min(axis=0)
    feature_max = X_train.max(axis=0)
    feature_bounds = (feature_min, feature_max)

    # Class weight for BCE when using class_weight balancing (no resampling)
    class_weight = None
    if balance_method == "class_weight":
        n_pos = int((y_train == 1).sum())
        n_neg = int((y_train == 0).sum())
        if n_pos > 0:
            class_weight = min(float(n_neg) / n_pos, MAX_POS_WEIGHT)

    return X_train, X_val, y_train, y_val, feature_cols, feature_bounds, scaler, class_weight


def get_dataloaders(X_train, y_train, X_val, y_val, batch_size=256, device="cpu"):
    """Create PyTorch DataLoader-style batches (we use numpy for simplicity; model will use torch)."""
    import torch
    from torch.utils.data import TensorDataset, DataLoader
    train_ds = TensorDataset(
        torch.from_numpy(X_train.astype(np.float32)),
        torch.from_numpy(y_train.astype(np.int64)),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_val.astype(np.float32)),
        torch.from_numpy(y_val.astype(np.int64)),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader
