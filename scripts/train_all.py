"""
Train all models: baseline, adversarial, gradient regularization.
Run from project root: python scripts/train_all.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from src.train import train_baseline, train_adversarial, train_gradreg

ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    print("Training baseline MLP...")
    train_baseline(DEVICE, epochs=20, save_path=str(ARTIFACTS / "fraud_mlp_baseline.pt"))
    print("Training adversarially robust MLP...")
    train_adversarial(DEVICE, epochs=20, save_path=str(ARTIFACTS / "fraud_mlp_adversarial.pt"))
    print("Training gradient-regularized MLP...")
    train_gradreg(DEVICE, epochs=20, save_path=str(ARTIFACTS / "fraud_mlp_gradreg.pt"))
    print("Done. Artifacts in", ARTIFACTS)


if __name__ == "__main__":
    main()
