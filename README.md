# White-Box Adversarial Evasion on Fraud Detection

End-to-end system for inference-time white-box adversarial attacks on a financial fraud detection model, with defenses and an interactive dashboard.

## Features

- **Baseline MLP** fraud classifier (PyTorch)
- **White-box attacks**: FGSM and PGD with feature-bound projection
- **Defenses**: Adversarial training, gradient regularization, adversarial example detector
- **Black-box attacks**: transfer attack matrix across baseline / adversarial / gradreg models, plus a shadow-model attack that crafts on a substitute and tests on the target
- **Dashboard**: Streamlit + Plotly — cleaner grouped layout, attack strength (ε), method selection, live probabilities, feature deltas, norm visualization, defense toggle, **Run experiment** (ASR/Recall vs ε), transfer heatmap, and shadow-model comparison

## Setup

1. **Create and activate virtual environment**

   ```bash
   cd /path/to/Mini_Project
   python3 -m venv venv
   source venv/bin/activate   # Linux/macOS
   # or: venv\Scripts\activate  # Windows
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

   If you see SSL errors, fix your network/proxy or use:

   ```bash
   pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt
   ```

   Alternatively, install packages one by one or use a corporate/private PyPI mirror if available.

3. **Train models** (required before running the dashboard)

   Uses **Credit Card Fraud** (OpenML 42175); training set is balanced via undersampling to reduce class bias.

   Train all three defense models:

   ```bash
   python scripts/train_all.py
   ```

   Or train individually:

   ```bash
   python src/train.py --mode baseline --epochs 20
   python src/train.py --mode adversarial --epochs 20
   python src/train.py --mode gradreg --epochs 20
   ```

   Checkpoints are saved under `artifacts/` (`fraud_mlp_baseline.pt`, etc.).

4. **Run the dashboard**

   ```bash
   streamlit run app.py
   ```

   Open the URL shown in the terminal (e.g. http://localhost:8501).

## Usage

- **Sidebar**: Choose defense model (baseline / adversarial / gradreg), optionally enable **adversarial detector**, set **ε** and **attack method** (FGSM or PGD), and pick a fraud sample.
- **Run single attack**: Runs one attack on the selected sample and shows before/after probability, L2/L∞ norms, feature change table, and detector score if enabled.
- **Run full experiment**: Sweeps ε from 0.01 to 0.5, runs FGSM and PGD for each saved model, and plots **ASR vs ε**, **Recall vs ε**, and **probability reduction vs ε** in tabs.
- **Transfer / black-box analysis**: Craft attacks on one model and evaluate how they transfer to the other models using a source-to-target heatmap and result table.
- **Shadow-model attack**: Train a lightweight substitute model on a subset of the data, generate adversarial examples on the shadow model, and measure transfer to the chosen target model.
- **Cleaner UI**: Grouped action buttons, a sample summary panel, section dividers, and separate tabs for transfer and shadow analysis.

## Project structure

```
Mini_Project/
├── app.py                 # Streamlit dashboard with white-box, transfer, and shadow-model analysis
├── requirements.txt
├── data/
│   └── load_data.py       # Synthetic fraud data + optional CSV/OpenML
├── src/
│   ├── model.py           # FraudMLP
│   ├── attacks.py        # FGSM, PGD
│   ├── constraints.py    # Feature projection
│   ├── detector.py       # Adversarial detector (train/predict/save/load)
│   ├── metrics.py        # ASR, recall, norms, prob reduction
│   ├── experiment.py     # Epsilon sweep, transfer matrix, and result aggregation
│   └── train.py          # Baseline, adversarial, gradreg training
├── scripts/
│   └── train_all.py      # Train all three models
└── artifacts/            # Model and detector checkpoints (created on first run)
```

## Data

By default the app uses the **Credit Card Fraud Detection** dataset from OpenML (ID **42175**: 492 frauds, 284,807 transactions). The training set is **balanced** via undersampling (keep all frauds, sample legit to 5× fraud count) so the model is not biased toward the majority class; validation remains imbalanced for realistic metrics.

To use OpenML with balancing in your own code:

```python
from data.load_data import load_fraud_data, CREDIT_CARD_FRAUD_OPENML_ID

X_train, X_val, y_train, y_val, feature_names, feature_bounds, scaler, class_weight = load_fraud_data(
    use_synthetic=False, data_path="openml", openml_id=CREDIT_CARD_FRAUD_OPENML_ID,
    balance_method="undersample", balance_ratio=5.0,
)
```

Options for `balance_method`: `"undersample"` (default), `"smote"`, `"class_weight"` (no resampling; use `class_weight` in BCE), or `None`. To use your own CSV, set the path and ensure a `Class` column (0 = legitimate, 1 = fraud).

## References

Based on the project document: *Adversarial Evasion Attacks on Fraud Detection Systems: A White-Box Robustness Study*.

## Running the end-to-end test

The test uses **OpenML** dataset **42175** (Credit Card Fraud Detection) with undersampling. Network access is required. From project root with venv activated run `python tests/test_e2e.py` or `pytest tests/test_e2e.py -v`. The test loads OpenML data, trains baseline (2 epochs), runs FGSM/PGD, runs the experiment (ASR/Recall vs epsilon), and trains the adversarial detector. The dashboard also includes transfer and shadow-model black-box analysis on top of these core flows.
